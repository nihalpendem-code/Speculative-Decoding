"""
Tree Attention
==============
Given a flat BFS-ordered token tree (parent_ids[i] < i), build a 2D
additive attention bias such that tree node i can only attend to:

    1. Every position in the verified prefix   (columns 0 … L-1)
    2. Itself and all its ancestors in the tree (columns L + ancestor_j)

This lets the target model verify ALL root-to-leaf paths in a SINGLE
forward pass, instead of one pass per path.

Mask convention (HuggingFace additive bias):
    0.0   → attention allowed
    -inf  → attention blocked

We provide two implementations:

    * build_tree_mask_torch()  – pure PyTorch, always available
    * build_tree_mask_triton() – Triton GPU kernel, ~10× faster for
                                 large trees (falls back to torch if
                                 Triton is unavailable)
"""

from __future__ import annotations
import torch
import torch.nn.functional as F
from typing import Optional
from tree import TokenTree

# ---------------------------------------------------------------------------
# Triton kernel  (ancestor-mask construction)
# ---------------------------------------------------------------------------

_TRITON_AVAILABLE = False
try:
    import triton
    import triton.language as tl
    _TRITON_AVAILABLE = True
except ImportError:
    pass

# Prefer the compiled CUDA C extension (fastest: raw CUDA kernel, no Python overhead)
_CUDA_EXT_AVAILABLE = False
try:
    import cuda_ops as _cuda_ops
    _CUDA_EXT_AVAILABLE = True
except ImportError:
    _cuda_ops = None


if _TRITON_AVAILABLE:
    @triton.jit
    def _ancestor_mask_kernel(
        parent_ids_ptr,   # *int32  [num_nodes]
        mask_ptr,         # *float32 [num_nodes, num_nodes]  (row-major)
        num_nodes: tl.constexpr,
    ):
        """
        Each program handles exactly ONE query node (grid = (num_nodes,)).
        It walks the ancestor chain sequentially (inherently serial per row)
        but all rows execute in parallel across GPU threads.

        The mask is stored as additive bias: 0.0 = attend, -inf = block.
        We initialise the tensor to -inf on the host, then set 0.0 for
        reachable positions here.
        """
        row = tl.program_id(0)

        current = row
        # Walk up the ancestor chain.  Max iterations = num_nodes (tree depth ≤ N).
        for _ in range(num_nodes):
            if current < 0:
                break
            offset = row * num_nodes + current
            tl.store(mask_ptr + offset, 0.0)
            current = tl.load(parent_ids_ptr + current).to(tl.int32)

    def build_tree_mask_triton(
        tree: TokenTree,
        device: str,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """
        Build additive attention bias [1, 1, N, L+N] using a Triton kernel
        for the ancestor sub-block.

        Speed: O(num_nodes × depth) work across num_nodes parallel threads.
        """
        N  = tree.num_nodes
        L  = tree.context_len
        T  = L + N   # total sequence length

        # Full mask starts as all-blocked
        mask = torch.full((N, T), float("-inf"), device=device, dtype=dtype)

        # 1. All tree nodes attend to the full prefix unconditionally
        mask[:, :L] = 0.0

        # 2. Ancestor sub-block: initialise to -inf, let kernel write 0.0
        tree_sub = torch.full((N, N), float("-inf"), device=device, dtype=dtype)
        parent_ids_gpu = tree.parent_ids.to(device=device, dtype=torch.int32).contiguous()

        _ancestor_mask_kernel[(N,)](
            parent_ids_gpu,
            tree_sub,
            num_nodes=N,
        )

        mask[:, L:] = tree_sub
        return mask.unsqueeze(0).unsqueeze(0)  # [1, 1, N, T]


# ---------------------------------------------------------------------------
# Pure-PyTorch fallback (always available)
# ---------------------------------------------------------------------------

def build_tree_mask_torch(
    tree: TokenTree,
    device: str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Build additive attention bias [1, 1, N, L+N] on the CPU then move it
    to `device`.  Uses iterative parent-pointer propagation.

    Complexity: O(N × depth).
    """
    N = tree.num_nodes
    L = tree.context_len
    T = L + N

    mask = torch.full((N, T), float("-inf"), dtype=dtype)

    # Every tree node sees the full prefix
    mask[:, :L] = 0.0

    parent_ids_cpu = tree.parent_ids.cpu().tolist()

    # Walk each node to its root
    for node in range(N):
        cur = node
        while cur >= 0:
            mask[node, L + cur] = 0.0
            cur = parent_ids_cpu[cur]   # -1 stops the loop

    return mask.unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, N, T]


# ---------------------------------------------------------------------------
# Public API: picks the fastest available implementation
# ---------------------------------------------------------------------------

def build_tree_mask(
    tree: TokenTree,
    device: str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Returns additive attention bias [1, 1, N, L+N].

    Priority: compiled CUDA C kernel → Triton → pure PyTorch.
    """
    if _CUDA_EXT_AVAILABLE and device.startswith("cuda"):
        # Use the raw CUDA kernel from csrc/kernels.cu
        N  = tree.num_nodes
        L  = tree.context_len
        T  = L + N
        parent_ids_gpu = tree.parent_ids.to(device=device, dtype=torch.int32).contiguous()
        # Kernel writes 0.0 at ancestor positions; rest stays -inf
        tree_sub = _cuda_ops.build_ancestor_mask(parent_ids_gpu)  # [N, N]
        mask = torch.full((N, T), float("-inf"), device=device, dtype=dtype)
        mask[:, :L] = 0.0       # all tree nodes attend to full prefix
        mask[:, L:] = tree_sub.to(dtype)
        return mask.unsqueeze(0).unsqueeze(0)   # [1, 1, N, T]

    if _TRITON_AVAILABLE and device.startswith("cuda"):
        return build_tree_mask_triton(tree, device, dtype)
    return build_tree_mask_torch(tree, device, dtype)


def build_full_sequence_mask(
    tree: TokenTree,
    device: str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Build a [1, 1, L+N, L+N] additive bias for a FULL forward pass
    (no KV-cache reuse).  The prefix portion is a standard causal mask.

    Use this when you pass the concatenated [prefix ‖ tree] sequence to
    the model without past_key_values.
    """
    N = tree.num_nodes
    L = tree.context_len
    T = L + N

    mask = torch.full((T, T), float("-inf"), dtype=dtype)

    # Prefix: standard causal
    causal_idx = torch.arange(L)
    mask[:L, :L] = torch.where(
        causal_idx.unsqueeze(0) <= causal_idx.unsqueeze(1),
        torch.zeros(L, L, dtype=dtype),
        torch.full((L, L), float("-inf"), dtype=dtype),
    )

    # Tree nodes: each sees full prefix + ancestors
    parent_ids_cpu = tree.parent_ids.cpu().tolist()
    for node in range(N):
        row = L + node
        mask[row, :L] = 0.0          # full prefix
        cur = node
        while cur >= 0:
            mask[row, L + cur] = 0.0
            cur = parent_ids_cpu[cur]

    return mask.unsqueeze(0).unsqueeze(0).to(device)


# ---------------------------------------------------------------------------
# Stand-alone tree attention (for unit tests / custom model loops)
# ---------------------------------------------------------------------------

def tree_scaled_dot_product_attention(
    query:     torch.Tensor,    # [B, H, N, d]
    key:       torch.Tensor,    # [B, H, T, d]  T = L + N
    value:     torch.Tensor,    # [B, H, T, d]
    tree_mask: torch.Tensor,    # [1, 1, N, T]  additive bias
    scale:     Optional[float] = None,
) -> torch.Tensor:
    """Wrapper around PyTorch SDPA with tree attention bias."""
    return F.scaled_dot_product_attention(
        query, key, value,
        attn_mask=tree_mask,
        dropout_p=0.0,
        scale=scale,
    )
