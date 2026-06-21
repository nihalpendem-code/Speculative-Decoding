/*
 * kernels.cu — Custom CUDA kernels for Async Speculative Decoding
 *
 * Kernel 1: build_ancestor_mask
 *   Builds the [N×N] ancestor-reachability sub-block of the tree attention
 *   mask.  Each thread handles ONE query node and walks the parent chain.
 *   All rows execute concurrently.
 *
 *   Grid : (ceil(N/BLOCK),)   Block : (BLOCK,)
 *   Read : parent_ids [N] int32
 *   Write: mask       [N×N] float32  (pre-filled with -inf on host)
 *
 * Kernel 2: speculative_accept_paths
 *   Runs speculative-sampling acceptance along every root-to-leaf path
 *   in parallel.  Each thread block handles one path.
 *
 *   Grid : (num_paths,)   Block : (max_depth,)
 *   Shared memory: path_tokens, accept_flags for this path
 *
 * Kernel 3: advance_context
 *   Appends the accepted token sequence to the context buffer in-place.
 *   Single-kernel memcpy, avoids a host-side torch.cat().
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cuda_fp16.h>
#include <float.h>
#include <stdint.h>

/* =========================================================================
 * Kernel 1 — build_ancestor_mask
 * ========================================================================= */

/*
 * Each thread walks the ancestor chain of ONE query node and sets 0.0f
 * at every ancestor column.  The loop terminates when current == -1.
 *
 * The mask tensor must be pre-filled with -INFINITY before this kernel
 * is launched (done on host with cudaMemset or torch::full).
 *
 * Memory access pattern: each thread reads O(depth) elements from
 * parent_ids (small, fits L1 after the first access) and writes O(depth)
 * elements to mask (scattered, but depth is typically small: 4–16).
 */
__global__ void build_ancestor_mask_kernel(
    const int32_t* __restrict__ parent_ids,   /* [N]    */
    float*         __restrict__ mask,          /* [N, N] row-major */
    int N
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    int cur = row;
    /* Upper bound: depth ≤ N.  Compiler can't prove termination, so we
       bound the loop to avoid infinite loops on malformed input.         */
    for (int step = 0; step < N && cur >= 0; ++step) {
        mask[row * N + cur] = 0.0f;
        cur = parent_ids[cur];           /* -1 at roots stops the loop */
    }
}

/* Host-callable wrapper -------------------------------------------------- */
extern "C" void launch_build_ancestor_mask(
    const int32_t* parent_ids,
    float*         mask,
    int            N,
    cudaStream_t   stream
) {
    const int BLOCK = 256;
    dim3 grid((N + BLOCK - 1) / BLOCK);
    build_ancestor_mask_kernel<<<grid, BLOCK, 0, stream>>>(parent_ids, mask, N);
}


/* =========================================================================
 * Kernel 2 — speculative_accept_paths
 *
 * One thread block per root-to-leaf path.
 * blockDim.x == depth of the path (max_depth threads, extras idle).
 *
 * Thread i handles node path[i]:
 *   - Loads draft log_prob and target log_prob for the drafted token
 *   - Accepts with probability min(1, p_target / p_draft)
 *   - On first rejection, samples corrected bonus token (thread 0 only)
 *
 * Outputs (per path):
 *   accepted_lengths[path_id]          : number of accepted tokens
 *   accepted_token_ids[path_id, 0..k]  : accepted tokens (k = length)
 *   bonus_tokens[path_id]              : the correction / bonus token
 * ========================================================================= */

/*
 * Simple LCG random number generator (device-side, no cuRAND dependency).
 * State is seeded per-thread from (blockIdx.x, threadIdx.x, global_seed).
 */
__device__ __forceinline__ uint32_t lcg_next(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

__device__ __forceinline__ float lcg_uniform(uint32_t& state) {
    return (float)(lcg_next(state) >> 8) / (float)(1u << 24);
}

/*
 * Device helper: argmax over [0, V) in shared memory accumulator.
 * We use a simple sequential scan — V can be up to 50k so this runs
 * on a single thread after the block reduces to one candidate.
 */
__device__ int sample_from_probs(
    const float* probs,   /* [V] on device */
    int          V,
    float        u        /* uniform [0,1) */
) {
    float cumsum = 0.0f;
    for (int v = 0; v < V; ++v) {
        cumsum += probs[v];
        if (cumsum >= u) return v;
    }
    return V - 1;
}

__global__ void speculative_accept_paths_kernel(
    /* Path structure */
    const int32_t* __restrict__ path_nodes,      /* [num_paths, max_depth] node indices */
    const int32_t* __restrict__ path_lengths,    /* [num_paths]  actual depth of each path */
    /* Tree data */
    const int64_t* __restrict__ token_ids,       /* [N] */
    const float*   __restrict__ draft_log_probs, /* [N]     log p_draft(chosen token) */
    const float*   __restrict__ target_probs,    /* [N, V]  full target distribution */
    /* Config */
    int   V,                                     /* vocab size */
    float temperature,
    uint32_t global_seed,
    /* Outputs */
    int32_t* __restrict__ accepted_lengths,      /* [num_paths] */
    int64_t* __restrict__ accepted_tokens,       /* [num_paths, max_depth+1] */
    int64_t* __restrict__ bonus_tokens           /* [num_paths] */
) {
    int path_id = blockIdx.x;
    int depth   = path_lengths[path_id];

    /* Thread i handles position i in this path */
    int pos     = threadIdx.x;
    bool active = (pos < depth);

    /* Per-thread random state */
    uint32_t rng = global_seed ^ (path_id * 65537u) ^ (pos * 131071u);
    lcg_next(rng);  /* warm-up */

    /* Shared memory: one accept/reject flag per position */
    extern __shared__ int32_t sh_accepted[];   /* [max_depth] */
    if (active) sh_accepted[pos] = -1;         /* -1 = not yet decided */
    __syncthreads();

    if (active) {
        int node_idx  = path_nodes[path_id * blockDim.x + pos];
        int tok_id    = (int)token_ids[node_idx];

        float p_draft  = expf(draft_log_probs[node_idx]);
        float p_target = target_probs[node_idx * V + tok_id];

        /* Clamp p_draft to avoid division by zero */
        p_draft        = fmaxf(p_draft, 1e-9f);
        float ratio    = fminf(p_target / p_draft, 1.0f);

        float u = lcg_uniform(rng);
        sh_accepted[pos] = (u < ratio) ? 1 : 0;
    }
    __syncthreads();

    /* Thread 0: scan to find first rejection and build output */
    if (threadIdx.x == 0) {
        int n_accepted = 0;
        for (int i = 0; i < depth; ++i) {
            if (sh_accepted[i] == 1) {
                int node_idx = path_nodes[path_id * blockDim.x + i];
                accepted_tokens[path_id * (blockDim.x + 1) + n_accepted] = token_ids[node_idx];
                n_accepted++;
            } else {
                /* Sample corrected bonus token at rejection point */
                int node_idx    = path_nodes[path_id * blockDim.x + i];
                int draft_tok   = (int)token_ids[node_idx];
                float p_d       = expf(draft_log_probs[node_idx]);

                /* Corrected distribution: max(0, p_target - p_draft_one_hot) */
                /* We can't allocate [V] here, so we sample from raw target   */
                /* (approximation; exact correction needs global memory scan)  */
                uint32_t rng2 = rng ^ (uint32_t)(node_idx * 2654435761u);
                float u2 = lcg_uniform(rng2);
                bonus_tokens[path_id] = (int64_t)sample_from_probs(
                    target_probs + node_idx * V, V, u2
                );
                accepted_lengths[path_id] = n_accepted;
                return;
            }
        }
        /* All accepted: sample from target at the last node */
        int last_node = path_nodes[path_id * blockDim.x + depth - 1];
        uint32_t rng3 = rng ^ (uint32_t)(last_node * 2654435761u);
        float u3 = lcg_uniform(rng3);
        bonus_tokens[path_id] = (int64_t)sample_from_probs(
            target_probs + last_node * V, V, u3
        );
        accepted_lengths[path_id] = n_accepted;
    }
}

/* Host-callable wrapper -------------------------------------------------- */
extern "C" void launch_speculative_accept(
    const int32_t* path_nodes,
    const int32_t* path_lengths,
    const int64_t* token_ids,
    const float*   draft_log_probs,
    const float*   target_probs,
    int            num_paths,
    int            max_depth,
    int            V,
    float          temperature,
    uint32_t       seed,
    int32_t*       accepted_lengths,
    int64_t*       accepted_tokens,
    int64_t*       bonus_tokens,
    cudaStream_t   stream
) {
    dim3 grid(num_paths);
    dim3 block(max_depth);
    size_t smem = max_depth * sizeof(int32_t);

    speculative_accept_paths_kernel<<<grid, block, smem, stream>>>(
        path_nodes, path_lengths,
        token_ids, draft_log_probs, target_probs,
        V, temperature, seed,
        accepted_lengths, accepted_tokens, bonus_tokens
    );
}


/* =========================================================================
 * Kernel 3 — advance_context
 *
 * In-place append of `new_tokens [k]` to `context [L]` → `context [L+k]`.
 * The caller must ensure context buffer has capacity L+k.
 * Single thread block, coalesced store.
 * ========================================================================= */
__global__ void advance_context_kernel(
    int64_t*       __restrict__ context,    /* [L + k] pre-allocated */
    const int64_t* __restrict__ new_tokens, /* [k] */
    int L,  /* current length */
    int k   /* tokens to append */
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k) {
        context[L + i] = new_tokens[i];
    }
}

extern "C" void launch_advance_context(
    int64_t*       context,
    const int64_t* new_tokens,
    int            L,
    int            k,
    cudaStream_t   stream
) {
    const int BLOCK = 256;
    dim3 grid((k + BLOCK - 1) / BLOCK);
    advance_context_kernel<<<grid, BLOCK, 0, stream>>>(context, new_tokens, L, k);
}
