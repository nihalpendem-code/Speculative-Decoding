"""
Shared-memory ring buffer — two backends, same API
====================================================

Backend A — CUDA IPC (preferred, requires built extension)
----------------------------------------------------------
Uses csrc/cuda_ring.cu which allocates the ring buffer directly in GPU
memory on the producer's device.  Both processes access it through a
cudaIpcMemHandle_t (64-byte opaque handle).  Push/pull are CUDA kernels
that use cuda::atomic<int64_t, thread_scope_system> for lock-free
coordination — zero CPU involvement after the initial handle exchange.

To enable:
    cd async_spec_decode && python csrc/setup.py build_ext --inplace

Backend B — CPU pinned shared tensors (fallback)
-------------------------------------------------
Pre-allocated CPU pinned tensors shared via torch.multiprocessing's
built-in CUDA IPC handle mechanism (share_memory_() on pinned tensors).
Coordination uses mp.Semaphore + mp.Lock (tiny overhead, always correct).
CUDA DMA engines copy from pinned host memory without CPU involvement.

Both backends expose identical push() / pull() / send_acceptance() /
recv_acceptance() methods so the worker code is unchanged.
"""

from __future__ import annotations
import torch
import torch.multiprocessing as mp
from typing import Optional
from tree import TokenTree

# Try to import the compiled CUDA extension
try:
    import cuda_ops as _cuda_ops
    _HAS_CUDA_EXT = True
except ImportError:
    _cuda_ops = None
    _HAS_CUDA_EXT = False


# ===========================================================================
# Backend A — GPU-side ring buffer via CUDA IPC
# ===========================================================================

class CudaIPCBuffer:
    """
    True zero-copy GPU ring buffer.

    The ring lives in GPU memory on `producer_device`.
    The consumer process receives a cudaIpcMemHandle_t (serialised as 64 bytes)
    and opens it with CudaRingBuffer.open_from_ipc() in its own address space.

    After handle exchange, push/pull are CUDA kernel launches — no host memory
    is touched per transfer.  Coordination uses cuda::atomic with
    thread_scope_system, visible across processes connected by NVLink or P2P.

    Acceptance channel: still uses CPU shared memory (tiny payload, rare).
    """

    def __init__(
        self,
        capacity: int,
        max_tree_nodes: int,
        max_context_len: int,
        producer_device: int = 0,
    ):
        assert _HAS_CUDA_EXT, "Build csrc/ first: python csrc/setup.py build_ext --inplace"
        self.capacity        = capacity
        self.max_tree_nodes  = max_tree_nodes
        self.max_context_len = max_context_len
        self.producer_device = producer_device

        # Allocate ring buffer in GPU memory (producer side)
        self._ring = _cuda_ops.CudaRingBuffer(
            capacity, max_tree_nodes, max_context_len, producer_device
        )
        # Serialised IPC handle — share this with the consumer process
        self._ipc_handle: bytes = self._ring.get_ipc_handle()

        # Acceptance channel (CPU shared memory — lightweight)
        def _shared(shape, dtype):
            return torch.zeros(shape, dtype=dtype).pin_memory().share_memory_()

        self._acc_tokens  = _shared((max_context_len,), torch.int64)
        self._acc_len     = mp.Value("q", 0)
        self._acc_flag    = mp.Value("b", False)
        self._acc_lock    = mp.Lock()

    def get_ipc_handle_bytes(self) -> bytes:
        return self._ipc_handle

    # ------------------------------------------------------------------
    # Pickle support for mp.Process(spawn)
    #
    # The C++ CudaRingBuffer holds a raw CUDA pointer that is only valid
    # in the process that allocated/opened it.  On pickle we carry only the
    # 64-byte IPC handle + shared-memory acceptance channel.  The child
    # must call init_in_worker(device_idx) before using the buffer.
    # ------------------------------------------------------------------

    def __getstate__(self):
        return {
            "ipc_handle":    self._ipc_handle,
            "capacity":      self.capacity,
            "max_tree_nodes":self.max_tree_nodes,
            "max_context_len":self.max_context_len,
            "_acc_tokens":   self._acc_tokens,
            "_acc_len":      self._acc_len,
            "_acc_flag":     self._acc_flag,
            "_acc_lock":     self._acc_lock,
        }

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._ring = None           # opened lazily by init_in_worker()
        self.producer_device = None

    def init_in_worker(self, device_idx: int) -> None:
        """
        Open the CUDA IPC handle inside the child process's CUDA context.
        Must be called before push() / pull() in every child process.
        """
        if not _HAS_CUDA_EXT:
            return
        if self._ring is not None:
            return  # already open in this process
        torch.cuda.set_device(device_idx)
        self._ring = _cuda_ops.CudaRingBuffer.open_from_ipc(
            self._ipc_handle,
            self.capacity, self.max_tree_nodes, self.max_context_len,
            device_idx,
        )
        self.producer_device = device_idx

    # ------------------------------------------------------------------ #
    # Draft → target
    # ------------------------------------------------------------------ #

    def push(self, tree: TokenTree, timeout: float = 2.0) -> bool:
        """Non-blocking GPU push.  Returns False if slot was not empty."""
        tok = tree.token_ids.cuda(self.producer_device)
        par = tree.parent_ids.cuda(self.producer_device)
        lp  = tree.draft_log_probs.cuda(self.producer_device)
        ctx = tree.context_ids.cuda(self.producer_device)
        return self._ring.push(tok, par, lp, ctx)

    def pull(self, timeout: float = 2.0) -> Optional[TokenTree]:
        """Non-blocking GPU pull.  Returns None if no READY slot."""
        result = self._ring.pull()
        if result is None:
            return None
        return TokenTree(
            token_ids       = result["token_ids"],
            parent_ids      = result["parent_ids"],
            draft_log_probs = result["draft_log_probs"],
            context_ids     = result["context_ids"],
        )

    # ------------------------------------------------------------------ #
    # Target → draft acceptance channel (CPU, lightweight)
    # ------------------------------------------------------------------ #

    def send_acceptance(self, context_ids: torch.Tensor) -> None:
        length = context_ids.shape[0]
        with self._acc_lock:
            self._acc_tokens[:length] = context_ids.cpu()
            self._acc_len.value = length
            self._acc_flag.value = True

    def recv_acceptance(self) -> Optional[torch.Tensor]:
        with self._acc_lock:
            if not self._acc_flag.value:
                return None
            tokens = self._acc_tokens[:int(self._acc_len.value)].clone()
            self._acc_flag.value = False
        return tokens


# ===========================================================================
# Backend B — CPU pinned shared tensors (always available)
# ===========================================================================

class TokenTreeBuffer:
    """
    Fallback ring buffer using CPU pinned shared memory.

    Coordination: mp.Semaphore + mp.Lock (CPU-side, cheap for rare events).
    Data transfer: CUDA DMA reads from pinned memory, so no CPU copy on the
    GPU side — effectively zero-copy once the DMA is started by .to(device).
    """

    SLOT_EMPTY = 0
    SLOT_READY = 1

    def __init__(
        self,
        capacity: int = 16,
        max_tree_nodes: int = 85,
        max_context_len: int = 1024,
    ) -> None:
        self.capacity        = capacity
        self.max_tree_nodes  = max_tree_nodes
        self.max_context_len = max_context_len

        def _shared(shape, dtype) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype).pin_memory().share_memory_()

        self.token_ids_buf   = _shared((capacity, max_tree_nodes),  torch.int64)
        self.parent_ids_buf  = _shared((capacity, max_tree_nodes),  torch.int32)
        self.draft_lp_buf    = _shared((capacity, max_tree_nodes),  torch.float32)
        self.context_ids_buf = _shared((capacity, max_context_len), torch.int64)
        self.num_nodes_buf   = _shared((capacity,),                  torch.int32)
        self.context_len_buf = _shared((capacity,),                  torch.int32)

        self._tail  = mp.Value("q", 0)
        self._head  = mp.Value("q", 0)
        self._items = mp.Semaphore(0)
        self._slots = mp.Semaphore(capacity)

        self._acc_tokens = _shared((max_context_len,), torch.int64)
        self._acc_len    = mp.Value("q", 0)
        self._acc_flag   = mp.Value("b", False)
        self._acc_lock   = mp.Lock()

    def push(self, tree: TokenTree, timeout: float = 2.0) -> bool:
        if not self._slots.acquire(timeout=timeout):
            return False
        with self._tail.get_lock():
            slot = int(self._tail.value % self.capacity)
            self._tail.value += 1

        nn = tree.num_nodes
        cl = tree.context_len
        self.num_nodes_buf[slot]                 = nn
        self.context_len_buf[slot]               = cl
        self.token_ids_buf[slot,   :nn]          = tree.token_ids.cpu()
        self.parent_ids_buf[slot,  :nn]          = tree.parent_ids.cpu()
        self.draft_lp_buf[slot,    :nn]          = tree.draft_log_probs.cpu()
        self.context_ids_buf[slot, :cl]          = tree.context_ids.cpu()

        self._items.release()
        return True

    def pull(self, timeout: float = 2.0) -> Optional[TokenTree]:
        if not self._items.acquire(timeout=timeout):
            return None
        with self._head.get_lock():
            slot = int(self._head.value % self.capacity)
            self._head.value += 1

        nn = int(self.num_nodes_buf[slot].item())
        cl = int(self.context_len_buf[slot].item())

        tree = TokenTree(
            token_ids       = self.token_ids_buf[slot, :nn].clone(),
            parent_ids      = self.parent_ids_buf[slot, :nn].clone(),
            draft_log_probs = self.draft_lp_buf[slot, :nn].clone(),
            context_ids     = self.context_ids_buf[slot, :cl].clone(),
        )
        self._slots.release()
        return tree

    def send_acceptance(self, context_ids: torch.Tensor) -> None:
        length = context_ids.shape[0]
        with self._acc_lock:
            self._acc_tokens[:length] = context_ids.cpu()
            self._acc_len.value = length
            self._acc_flag.value = True

    def recv_acceptance(self) -> Optional[torch.Tensor]:
        with self._acc_lock:
            if not self._acc_flag.value:
                return None
            tokens = self._acc_tokens[:int(self._acc_len.value)].clone()
            self._acc_flag.value = False
        return tokens

    def init_in_worker(self, device_idx: int) -> None:
        """No-op — CPU buffer needs no per-process initialisation."""
        pass

    def qsize(self) -> int:
        return max(0, int(self._tail.value) - int(self._head.value))


# ===========================================================================
# Factory — pick best backend automatically
# ===========================================================================

def make_buffer(
    capacity: int,
    max_tree_nodes: int,
    max_context_len: int,
    producer_device: int = 0,
    force_cpu: bool = False,
) -> TokenTreeBuffer:
    """
    Returns a CudaIPCBuffer when the CUDA extension is compiled,
    otherwise falls back to the CPU-pinned TokenTreeBuffer.
    """
    if _HAS_CUDA_EXT and not force_cpu:
        return CudaIPCBuffer(capacity, max_tree_nodes, max_context_len, producer_device)
    return TokenTreeBuffer(capacity, max_tree_nodes, max_context_len)
