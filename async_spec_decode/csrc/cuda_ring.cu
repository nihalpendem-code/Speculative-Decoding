/*
 * cuda_ring.cu — GPU-side lockless ring buffer using CUDA atomics + IPC
 *
 * This file implements the actual zero-copy inter-process ring buffer that
 * lives in GPU memory.  Both the draft process and target process see the
 * SAME physical GPU memory pages via CUDA IPC handles — no host involvement
 * after the initial setup.
 *
 * Memory layout (single contiguous cudaMalloc)
 * ─────────────────────────────────────────────
 *   [0]                RingHeader (128-byte aligned, system-scope atomics)
 *   [128]              SlotMeta[capacity]    (32 bytes each)
 *   [128 + meta_size]  SlotData[capacity]    (variable, max_bytes_per_slot each)
 *
 * SlotMeta: {atomic<int32> state, int32 num_nodes, int32 context_len, pad}
 * SlotData:  token_ids + parent_ids + draft_log_probs + context_ids concatenated
 *
 * Atomic protocol (SPSC, no ABA hazard for single producer / single consumer)
 * ─────────────────────────────────────────────────────────────────────────────
 *  Producer (draft):
 *    1. CAS slot_state EMPTY → WRITING
 *    2. Write payload
 *    3. atomic_store(slot_state, READY, release)
 *    4. atomic_fetch_add(tail, 1, release)
 *
 *  Consumer (target):
 *    1. Spin-wait on slot_state == READY (acquire)
 *    2. CAS slot_state READY → READING
 *    3. Read payload
 *    4. atomic_store(slot_state, EMPTY, release)
 *    5. atomic_fetch_add(head, 1, relaxed)
 *
 * The head/tail counters are monotonically increasing; the slot index is
 * (counter % capacity).  With a single producer and single consumer there
 * is no slot double-claim without the CAS.
 *
 * CUDA IPC
 * ─────────
 *   - Producer calls cudaIpcGetMemHandle() → 64-byte handle → serialised
 *     to shared-memory (torch mp) or a file descriptor.
 *   - Consumer calls cudaIpcOpenMemHandle() → same VA on the consumer device.
 *   - Both processes then call kernels that read/write through this VA.
 *
 *   NVLink / P2P: if draft (cuda:0) and target (cuda:1) are NVLink-connected,
 *   cudaDeviceEnablePeerAccess allows the target to directly read draft VRAM.
 *   We currently allocate the ring buffer on the PRODUCER (draft) GPU.
 *
 * Build
 * ─────
 *   Compiled via csrc/setup.py as a torch CUDAExtension.
 *   Requires CUDA >= 11.0 for cuda::atomic with thread_scope_system.
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cuda/atomic>
#include <cuda/std/type_traits>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

/* =========================================================================
 * Shared data structures (must match Python-side layout exactly)
 * ========================================================================= */

enum SlotState : int32_t {
    SLOT_EMPTY   = 0,
    SLOT_WRITING = 1,
    SLOT_READY   = 2,
    SLOT_READING = 3,
};

/*
 * RingHeader lives at the very start of the IPC allocation.
 * system-scope atomics guarantee visibility across processes and devices
 * (requires cudaDeviceEnablePeerAccess or Unified Memory).
 */
struct alignas(128) RingHeader {
    cuda::atomic<int64_t, cuda::thread_scope_system> tail;   /* producer counter */
    cuda::atomic<int64_t, cuda::thread_scope_system> head;   /* consumer counter */
    int32_t capacity;
    int32_t max_tree_nodes;
    int32_t max_context_len;
    int32_t _pad[17];                    /* pad to 128 bytes               */
};
static_assert(sizeof(RingHeader) == 128, "RingHeader must be 128 bytes");

/*
 * Per-slot metadata (32 bytes, 8-byte aligned).
 */
struct alignas(8) SlotMeta {
    cuda::atomic<int32_t, cuda::thread_scope_system> state;  /* SlotState enum */
    int32_t  num_nodes;
    int32_t  context_len;
    int32_t  _pad;
};
static_assert(sizeof(SlotMeta) == 16, "SlotMeta must be 16 bytes");

/*
 * Per-slot data layout (all fields packed sequentially):
 *   token_ids    : [max_tree_nodes]  int64
 *   parent_ids   : [max_tree_nodes]  int32
 *   draft_lp     : [max_tree_nodes]  float32
 *   context_ids  : [max_context_len] int64
 *
 * Total bytes per slot:
 *   max_tree_nodes*(8+4+4) + max_context_len*8
 */
__host__ __device__ inline size_t slot_data_bytes(int max_tree_nodes, int max_context_len) {
    return (size_t)max_tree_nodes * (8 + 4 + 4) + (size_t)max_context_len * 8;
}

__host__ __device__ inline size_t ring_total_bytes(
    int capacity, int max_tree_nodes, int max_context_len
) {
    return sizeof(RingHeader)
         + (size_t)capacity * sizeof(SlotMeta)
         + (size_t)capacity * slot_data_bytes(max_tree_nodes, max_context_len);
}


/* =========================================================================
 * Pointer arithmetic helpers (device + host)
 * ========================================================================= */

__host__ __device__ inline RingHeader* get_header(void* base) {
    return reinterpret_cast<RingHeader*>(base);
}

__host__ __device__ inline SlotMeta* get_meta(void* base, int capacity) {
    return reinterpret_cast<SlotMeta*>(
        (char*)base + sizeof(RingHeader)
    );
}

__host__ __device__ inline char* get_data_base(void* base, int capacity) {
    return (char*)base
         + sizeof(RingHeader)
         + (size_t)capacity * sizeof(SlotMeta);
}

__host__ __device__ inline char* get_slot_data(
    void* base, int capacity, int max_tree_nodes, int max_context_len, int slot
) {
    return get_data_base(base, capacity)
         + (size_t)slot * slot_data_bytes(max_tree_nodes, max_context_len);
}

/* Typed accessors into slot data */
__host__ __device__ inline int64_t* slot_token_ids(char* sd, int max_tree_nodes) {
    return reinterpret_cast<int64_t*>(sd);
}
__host__ __device__ inline int32_t* slot_parent_ids(char* sd, int max_tree_nodes) {
    return reinterpret_cast<int32_t*>(sd + (size_t)max_tree_nodes * 8);
}
__host__ __device__ inline float* slot_draft_lp(char* sd, int max_tree_nodes) {
    return reinterpret_cast<float*>(sd + (size_t)max_tree_nodes * (8 + 4));
}
__host__ __device__ inline int64_t* slot_context_ids(char* sd, int max_tree_nodes) {
    return reinterpret_cast<int64_t*>(sd + (size_t)max_tree_nodes * (8 + 4 + 4));
}


/* =========================================================================
 * Kernel: ring_push
 *
 * Draft process calls this to write a token tree into the next available slot.
 *
 * Grid  : (1, 1, 1)   — single-CTA for correctness; data writes use all threads
 * Block : (BLOCK, 1, 1) where BLOCK = 256 (for coalesced memcpy within the CTA)
 *
 * The CAS on slot_state is done by thread 0.  All threads cooperate on
 * the data memcpy portion.
 * ========================================================================= */
__global__ void ring_push_kernel(
    void*          ring_base,
    int            capacity,
    int            max_tree_nodes,
    int            max_context_len,
    /* Payload from caller */
    const int64_t* token_ids,      /* [num_nodes] */
    const int32_t* parent_ids,     /* [num_nodes] */
    const float*   draft_lp,       /* [num_nodes] */
    const int64_t* context_ids,    /* [context_len] */
    int            num_nodes,
    int            context_len,
    /* Output: did we succeed? */
    int*           success_flag
) {
    RingHeader* hdr  = get_header(ring_base);
    SlotMeta*   meta = get_meta(ring_base, capacity);

    /* --- Thread 0: claim the slot with CAS --- */
    __shared__ int sh_slot;
    if (threadIdx.x == 0) {
        sh_slot = -1;
        /* Try to claim the next tail slot */
        int64_t cur_tail = hdr->tail.load(cuda::memory_order_relaxed);
        int slot = (int)(cur_tail % capacity);

        int32_t expected = SLOT_EMPTY;
        bool ok = meta[slot].state.compare_exchange_strong(
            expected, SLOT_WRITING,
            cuda::memory_order_acquire,
            cuda::memory_order_relaxed
        );
        if (ok) {
            hdr->tail.fetch_add(1, cuda::memory_order_release);
            meta[slot].num_nodes   = num_nodes;
            meta[slot].context_len = context_len;
            sh_slot = slot;
        }
        *success_flag = ok ? 1 : 0;
    }
    __syncthreads();

    if (sh_slot < 0) return;   /* slot was not empty, abort */

    int slot  = sh_slot;
    char* sd  = get_slot_data(ring_base, capacity, max_tree_nodes, max_context_len, slot);

    /* --- All threads: parallel memcpy of payload into slot data --- */

    /* token_ids [num_nodes × 8 bytes] */
    int64_t* dst_tok = slot_token_ids(sd, max_tree_nodes);
    for (int i = threadIdx.x; i < num_nodes; i += blockDim.x)
        dst_tok[i] = token_ids[i];

    /* parent_ids [num_nodes × 4 bytes] */
    int32_t* dst_par = slot_parent_ids(sd, max_tree_nodes);
    for (int i = threadIdx.x; i < num_nodes; i += blockDim.x)
        dst_par[i] = parent_ids[i];

    /* draft_lp [num_nodes × 4 bytes] */
    float* dst_lp = slot_draft_lp(sd, max_tree_nodes);
    for (int i = threadIdx.x; i < num_nodes; i += blockDim.x)
        dst_lp[i] = draft_lp[i];

    /* context_ids [context_len × 8 bytes] */
    int64_t* dst_ctx = slot_context_ids(sd, max_tree_nodes);
    for (int i = threadIdx.x; i < context_len; i += blockDim.x)
        dst_ctx[i] = context_ids[i];

    __syncthreads();

    /* --- Thread 0: publish the slot --- */
    if (threadIdx.x == 0) {
        meta[slot].state.store(SLOT_READY, cuda::memory_order_release);
    }
}


/* =========================================================================
 * Kernel: ring_pull
 *
 * Target process calls this to read the next ready slot.
 * Grid/Block: same strategy as ring_push.
 * ========================================================================= */
__global__ void ring_pull_kernel(
    void*    ring_base,
    int      capacity,
    int      max_tree_nodes,
    int      max_context_len,
    /* Output buffers (pre-allocated on target device) */
    int64_t* out_token_ids,    /* [max_tree_nodes] */
    int32_t* out_parent_ids,   /* [max_tree_nodes] */
    float*   out_draft_lp,     /* [max_tree_nodes] */
    int64_t* out_context_ids,  /* [max_context_len] */
    int32_t* out_num_nodes,    /* scalar */
    int32_t* out_context_len,  /* scalar */
    int*     success_flag
) {
    RingHeader* hdr  = get_header(ring_base);
    SlotMeta*   meta = get_meta(ring_base, capacity);

    __shared__ int sh_slot;
    if (threadIdx.x == 0) {
        sh_slot = -1;
        int64_t cur_head = hdr->head.load(cuda::memory_order_relaxed);
        int64_t cur_tail = hdr->tail.load(cuda::memory_order_acquire);

        if (cur_head >= cur_tail) {
            /* Buffer empty */
            *success_flag = 0;
        } else {
            int slot = (int)(cur_head % capacity);
            int32_t expected = SLOT_READY;
            bool ok = meta[slot].state.compare_exchange_strong(
                expected, SLOT_READING,
                cuda::memory_order_acquire,
                cuda::memory_order_relaxed
            );
            if (ok) {
                *out_num_nodes  = meta[slot].num_nodes;
                *out_context_len = meta[slot].context_len;
                hdr->head.fetch_add(1, cuda::memory_order_relaxed);
                sh_slot = slot;
            }
            *success_flag = ok ? 1 : 0;
        }
    }
    __syncthreads();

    if (sh_slot < 0) return;

    int  slot       = sh_slot;
    char* sd        = get_slot_data(ring_base, capacity, max_tree_nodes, max_context_len, slot);
    int  num_nodes  = *out_num_nodes;
    int  ctx_len    = *out_context_len;

    const int64_t* src_tok = slot_token_ids(sd, max_tree_nodes);
    for (int i = threadIdx.x; i < num_nodes; i += blockDim.x)
        out_token_ids[i] = src_tok[i];

    const int32_t* src_par = slot_parent_ids(sd, max_tree_nodes);
    for (int i = threadIdx.x; i < num_nodes; i += blockDim.x)
        out_parent_ids[i] = src_par[i];

    const float* src_lp = slot_draft_lp(sd, max_tree_nodes);
    for (int i = threadIdx.x; i < num_nodes; i += blockDim.x)
        out_draft_lp[i] = src_lp[i];

    const int64_t* src_ctx = slot_context_ids(sd, max_tree_nodes);
    for (int i = threadIdx.x; i < ctx_len; i += blockDim.x)
        out_context_ids[i] = src_ctx[i];

    __syncthreads();

    if (threadIdx.x == 0) {
        meta[slot].state.store(SLOT_EMPTY, cuda::memory_order_release);
    }
}


/* =========================================================================
 * Host-callable C wrappers (called from ext.cpp / Python via ctypes/pybind)
 * ========================================================================= */

extern "C" {

/*
 * Allocate the ring buffer in GPU memory and return a raw pointer.
 * The caller is responsible for sharing it via cudaIpcGetMemHandle.
 */
cudaError_t cuda_ring_alloc(
    void**  out_ptr,
    int     capacity,
    int     max_tree_nodes,
    int     max_context_len
) {
    size_t n = ring_total_bytes(capacity, max_tree_nodes, max_context_len);
    cudaError_t err = cudaMalloc(out_ptr, n);
    if (err != cudaSuccess) return err;

    err = cudaMemset(*out_ptr, 0, n);
    if (err != cudaSuccess) { cudaFree(*out_ptr); return err; }

    /* Initialise header */
    RingHeader h;
    memset(&h, 0, sizeof(h));
    h.capacity        = capacity;
    h.max_tree_nodes  = max_tree_nodes;
    h.max_context_len = max_context_len;
    /* Atomic fields initialise to 0 via cudaMemset above.
       We write the int fields explicitly.                   */
    cudaMemcpy(*out_ptr, &h, sizeof(h), cudaMemcpyHostToDevice);

    return cudaSuccess;
}

void cuda_ring_free(void* ptr) { cudaFree(ptr); }

/*
 * Get the 64-byte IPC handle for the ring buffer allocation.
 * Serialise the bytes into `handle_bytes` (caller provides 64-byte buffer).
 */
cudaError_t cuda_ring_get_ipc_handle(void* ring_ptr, uint8_t* handle_bytes) {
    cudaIpcMemHandle_t h;
    cudaError_t err = cudaIpcGetMemHandle(&h, ring_ptr);
    if (err == cudaSuccess) memcpy(handle_bytes, &h, sizeof(h));
    return err;
}

/*
 * Open an IPC handle received from the producer process.
 * Returns the device pointer valid in THIS process's address space.
 */
cudaError_t cuda_ring_open_ipc_handle(
    const uint8_t* handle_bytes,
    void**         out_ptr
) {
    cudaIpcMemHandle_t h;
    memcpy(&h, handle_bytes, sizeof(h));
    return cudaIpcOpenMemHandle(out_ptr, h, cudaIpcMemLazyEnablePeerAccess);
}

void cuda_ring_close_ipc_handle(void* ptr) {
    cudaIpcCloseMemHandle(ptr);
}

/*
 * Launch ring_push.  Returns 1 in *success (on device) if a slot was claimed.
 */
cudaError_t cuda_ring_push(
    void*          ring_ptr,
    int            capacity,
    int            max_tree_nodes,
    int            max_context_len,
    const int64_t* token_ids,
    const int32_t* parent_ids,
    const float*   draft_lp,
    const int64_t* context_ids,
    int            num_nodes,
    int            context_len,
    int*           d_success,     /* device int */
    cudaStream_t   stream
) {
    ring_push_kernel<<<1, 256, 0, stream>>>(
        ring_ptr, capacity, max_tree_nodes, max_context_len,
        token_ids, parent_ids, draft_lp, context_ids,
        num_nodes, context_len,
        d_success
    );
    return cudaGetLastError();
}

/*
 * Launch ring_pull.  Returns 1 in *success if a READY slot was found.
 */
cudaError_t cuda_ring_pull(
    void*    ring_ptr,
    int      capacity,
    int      max_tree_nodes,
    int      max_context_len,
    int64_t* out_token_ids,
    int32_t* out_parent_ids,
    float*   out_draft_lp,
    int64_t* out_context_ids,
    int32_t* out_num_nodes,
    int32_t* out_context_len,
    int*     d_success,
    cudaStream_t stream
) {
    ring_pull_kernel<<<1, 256, 0, stream>>>(
        ring_ptr, capacity, max_tree_nodes, max_context_len,
        out_token_ids, out_parent_ids, out_draft_lp, out_context_ids,
        out_num_nodes, out_context_len,
        d_success
    );
    return cudaGetLastError();
}

} /* extern "C" */
