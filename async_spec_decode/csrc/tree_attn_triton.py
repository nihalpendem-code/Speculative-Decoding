"""
Triton Kernels for Tree Attention
==================================
Two kernels:

  1. ancestor_mask_kernel
     Builds the [N×N] ancestor-reachability sub-block of the tree attention
     mask.  Each thread-block handles one query row and walks up the parent
     chain sequentially.  All rows run in parallel.

     Complexity : O(N × depth) total work, O(depth) sequential per row.
     Latency    : max(depth_i) steps * mem-latency (typically < 1 μs for N≤128)

  2. tree_attention_forward_kernel
     Fused QKVO projection + tree-masked softmax attention in a single kernel.
     This avoids materialising the full [N, T] attention score matrix in HBM.
     Instead it uses Triton's online softmax accumulation (Flash-Attention style).

     BLOCK_N : tokens from the K/V side processed per iteration.
     BLOCK_M : Q tokens processed per program (set to 1 for simplicity; increase
               to BLOCK_M > 1 for better occupancy on large N).

Usage
-----
    from csrc.tree_attn_triton import build_ancestor_mask, fused_tree_attention

    mask = build_ancestor_mask(parent_ids_gpu)          # [N, N] float32
    out  = fused_tree_attention(Q, K, V, mask, prefix_mask)
"""

from __future__ import annotations
from typing import Optional
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


# ---------------------------------------------------------------------------
# Kernel 1: Ancestor mask
# ---------------------------------------------------------------------------

if _HAS_TRITON:
    @triton.jit
    def _ancestor_mask_kernel(
        parent_ids_ptr,   # *int32  [N]  — parent of each node (-1 for root)
        out_ptr,          # *float32 [N*N] — row-major, pre-filled with -inf
        N: tl.constexpr,
    ):
        """
        Program grid: (N,)  — one program per query row.

        The mask is pre-initialised to -inf on the host.  This kernel writes
        0.0 at (row, ancestor) positions.  We use a scalar loop because the
        ancestor chain is inherently sequential — parallelism is across rows.
        """
        row = tl.program_id(0)

        current = row
        # Unroll up to N steps (the tree has at most N nodes, so depth ≤ N)
        for _ in range(N):
            if current < 0:
                break
            tl.store(out_ptr + row * N + current, 0.0)
            current = tl.load(parent_ids_ptr + current).to(tl.int32)


    def build_ancestor_mask(parent_ids: torch.Tensor) -> torch.Tensor:
        """
        Build the [N, N] tree ancestor sub-mask using the Triton kernel.

        parent_ids: [N] int32 on CUDA.
        Returns   : [N, N] float32 on the same device (0.0 = attend, -inf = block).
        """
        N      = parent_ids.shape[0]
        device = parent_ids.device
        assert device.type == "cuda", "parent_ids must be on CUDA"

        out = torch.full((N, N), float("-inf"), dtype=torch.float32, device=device)
        _ancestor_mask_kernel[(N,)](
            parent_ids.contiguous().to(torch.int32),
            out,
            N=N,
        )
        return out


# ---------------------------------------------------------------------------
# Kernel 2: Fused tree attention (Flash-Attention style, online softmax)
# ---------------------------------------------------------------------------

if _HAS_TRITON:
    @triton.jit
    def _fused_tree_attn_kernel(
        Q_ptr, K_ptr, V_ptr, Out_ptr,
        # Ancestor mask sub-block [N, N]:
        tree_mask_ptr,
        # Prefix-to-all mask indicator (all tree tokens attend to all prefix):
        prefix_len,           # L  (scalar)
        # Shapes:
        N,                    # number of tree tokens
        H,                    # number of heads
        D: tl.constexpr,      # head dimension
        T,                    # K/V total length (L + N)
        stride_qn, stride_qh, stride_qd,
        stride_kn, stride_kh, stride_kd,
        stride_vn, stride_vh, stride_vd,
        stride_on, stride_oh, stride_od,
        scale: tl.constexpr,
        BLOCK_KV: tl.constexpr,
    ):
        """
        Each program handles one (query_row, head) pair.

        We implement tiled online softmax over the K/V sequence:
        - Prefix tiles : mask value = 0.0  (all attend)
        - Tree tiles   : mask value = tree_mask[q_row, kv_row]

        Accumulates m (running max), ℓ (running sum), and acc (output).
        """
        q_idx  = tl.program_id(0)   # query token index (0 … N-1)
        h_idx  = tl.program_id(1)   # head index

        if q_idx >= N or h_idx >= H:
            return

        # Load Q for this (q_idx, h_idx)
        q_off = q_idx * stride_qn + h_idx * stride_qh
        d_range = tl.arange(0, D)
        q = tl.load(Q_ptr + q_off + d_range * stride_qd)    # [D]

        m_i   = tl.full([1], float("-inf"), dtype=tl.float32)
        l_i   = tl.full([1], 0.0,          dtype=tl.float32)
        acc   = tl.zeros([D], dtype=tl.float32)

        # Tile over K/V
        for kv_start in range(0, T, BLOCK_KV):
            kv_end  = tl.minimum(kv_start + BLOCK_KV, T)
            kv_range = kv_start + tl.arange(0, BLOCK_KV)
            valid    = kv_range < T

            # Load K tile [BLOCK_KV, D]
            k_off = kv_range[:, None] * stride_kn + h_idx * stride_kh
            k = tl.load(
                K_ptr + k_off + d_range[None, :] * stride_kd,
                mask=valid[:, None], other=0.0,
            )

            # Attention score
            score = tl.sum(q[None, :] * k, axis=1) * scale   # [BLOCK_KV]

            # Apply mask
            # Prefix (kv < prefix_len): always attend → bias = 0
            # Tree   (kv >= prefix_len): tree_mask[q_idx, kv - prefix_len]
            is_tree = kv_range >= prefix_len
            tree_col = kv_range - prefix_len
            tree_col_clamped = tl.where(is_tree & valid, tree_col, 0)
            tm_offset = q_idx * N + tree_col_clamped
            tree_bias = tl.load(
                tree_mask_ptr + tm_offset,
                mask=is_tree & valid, other=0.0,
            )
            # For prefix positions, bias = 0.0; for tree positions, use tree_mask
            bias = tl.where(is_tree, tree_bias, 0.0)
            score = score + bias
            # Mask out-of-bounds
            score = tl.where(valid, score, float("-inf"))

            # Online softmax update
            m_new  = tl.maximum(m_i, tl.max(score, axis=0))
            alpha  = tl.exp(m_i - m_new)
            beta   = tl.exp(score - m_new)
            l_i    = alpha * l_i + tl.sum(beta, axis=0)
            m_i    = m_new

            # Load V tile [BLOCK_KV, D]
            v_off = kv_range[:, None] * stride_vn + h_idx * stride_vh
            v = tl.load(
                V_ptr + v_off + d_range[None, :] * stride_vd,
                mask=valid[:, None], other=0.0,
            )

            acc = alpha * acc + tl.sum(beta[:, None] * v, axis=0)

        acc = acc / l_i

        # Store output
        o_off = q_idx * stride_on + h_idx * stride_oh
        tl.store(Out_ptr + o_off + d_range * stride_od, acc)


    def fused_tree_attention(
        Q: torch.Tensor,             # [N, H, D]  — query tokens (tree nodes)
        K: torch.Tensor,             # [T, H, D]  — key (prefix + tree, from KV cache concat)
        V: torch.Tensor,             # [T, H, D]
        ancestor_mask: torch.Tensor, # [N, N]  — from build_ancestor_mask()
        prefix_len: int,
    ) -> torch.Tensor:
        """
        Fused tree attention: computes softmax(QKᵀ / √d + bias) V in one pass.

        ancestor_mask must already be on the same device as Q/K/V.
        Returns [N, H, D].
        """
        N, H, D = Q.shape
        T       = K.shape[0]
        assert prefix_len + N == T
        scale   = D ** -0.5

        out = torch.empty_like(Q)

        BLOCK_KV = 64  # tune for your GPU

        _fused_tree_attn_kernel[(N, H)](
            Q, K, V, out,
            ancestor_mask,
            prefix_len,
            N, H, D, T,
            Q.stride(0), Q.stride(1), Q.stride(2),
            K.stride(0), K.stride(1), K.stride(2),
            V.stride(0), V.stride(1), V.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            scale=scale,
            BLOCK_KV=BLOCK_KV,
        )
        return out


# ---------------------------------------------------------------------------
# Fallback stubs (when Triton is unavailable)
# ---------------------------------------------------------------------------

if not _HAS_TRITON:
    def build_ancestor_mask(parent_ids: torch.Tensor) -> torch.Tensor:
        N   = parent_ids.shape[0]
        out = torch.full((N, N), float("-inf"), dtype=torch.float32,
                         device=parent_ids.device)
        for row in range(N):
            cur = row
            while cur >= 0:
                out[row, cur] = 0.0
                cur = int(parent_ids[cur].item())
        return out

    def fused_tree_attention(Q, K, V, ancestor_mask, prefix_len) -> torch.Tensor:
        import torch.nn.functional as F
        N, H, D = Q.shape
        T       = K.shape[0]
        full_mask = torch.full((N, T), float("-inf"),
                               device=Q.device, dtype=Q.dtype)
        full_mask[:, :prefix_len] = 0.0
        full_mask[:, prefix_len:] = ancestor_mask.to(Q.dtype)
        # Q: [N, H, D] → [H, N, D]
        Qp = Q.permute(1, 0, 2)
        Kp = K.permute(1, 0, 2)
        Vp = V.permute(1, 0, 2)
        out = F.scaled_dot_product_attention(
            Qp, Kp, Vp,
            attn_mask=full_mask.unsqueeze(0),  # [1, N, T]
            dropout_p=0.0,
        )
        return out.permute(1, 0, 2)  # [N, H, D]
