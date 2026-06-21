/*
 * ext.cpp — PyTorch C++ extension binding
 *
 * Exposes the CUDA kernels in kernels.cu and cuda_ring.cu to Python
 * via torch.utils.cpp_extension.
 *
 * Python usage (after build):
 *
 *     import torch
 *     from csrc import cuda_ops
 *
 *     # Tree attention mask
 *     mask = cuda_ops.build_ancestor_mask(parent_ids_int32_cuda)
 *
 *     # GPU ring buffer
 *     ring = cuda_ops.CudaRingBuffer(capacity=16, max_tree_nodes=85, max_context_len=1024, device=0)
 *     ok   = ring.push(token_ids, parent_ids, draft_lp, context_ids, stream_ptr)
 *     tree = ring.pull(stream_ptr)
 *
 *     # Speculative acceptance
 *     lengths, tokens, bonus = cuda_ops.speculative_accept(
 *         path_nodes, path_lengths, token_ids, draft_lp, target_probs, temperature, seed
 *     )
 */

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

/* ── Forward declarations of C wrappers in .cu files ─────────────────────── */
extern "C" {
    void launch_build_ancestor_mask(
        const int32_t*, float*, int, cudaStream_t);

    void launch_speculative_accept(
        const int32_t*, const int32_t*,
        const int64_t*, const float*, const float*,
        int, int, int, float, uint32_t,
        int32_t*, int64_t*, int64_t*,
        cudaStream_t);

    void launch_advance_context(
        int64_t*, const int64_t*, int, int, cudaStream_t);

    cudaError_t cuda_ring_alloc(void**, int, int, int);
    void        cuda_ring_free(void*);
    cudaError_t cuda_ring_get_ipc_handle(void*, uint8_t*);
    cudaError_t cuda_ring_open_ipc_handle(const uint8_t*, void**);
    void        cuda_ring_close_ipc_handle(void*);

    cudaError_t cuda_ring_push(
        void*, int, int, int,
        const int64_t*, const int32_t*, const float*, const int64_t*,
        int, int, int*, cudaStream_t);

    cudaError_t cuda_ring_pull(
        void*, int, int, int,
        int64_t*, int32_t*, float*, int64_t*,
        int32_t*, int32_t*, int*, cudaStream_t);
}

static void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string(msg) + ": " + cudaGetErrorString(err));
    }
}


/* ── Kernel 1: ancestor mask ─────────────────────────────────────────────── */

torch::Tensor build_ancestor_mask(torch::Tensor parent_ids) {
    TORCH_CHECK(parent_ids.device().is_cuda(),  "parent_ids must be on CUDA");
    TORCH_CHECK(parent_ids.dtype() == torch::kInt32, "parent_ids must be int32");
    TORCH_CHECK(parent_ids.is_contiguous(), "parent_ids must be contiguous");

    int N     = parent_ids.size(0);
    auto opts = parent_ids.options().dtype(torch::kFloat32);
    auto mask = torch::full({N, N},
                            -std::numeric_limits<float>::infinity(),
                            opts);

    auto stream = at::cuda::getCurrentCUDAStream(parent_ids.device().index());
    launch_build_ancestor_mask(
        parent_ids.data_ptr<int32_t>(),
        mask.data_ptr<float>(),
        N,
        stream.stream()
    );
    return mask;
}


/* ── Kernel 2: speculative accept ────────────────────────────────────────── */

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
speculative_accept_cuda(
    torch::Tensor path_nodes,     /* [num_paths, max_depth]  int32 */
    torch::Tensor path_lengths,   /* [num_paths]             int32 */
    torch::Tensor token_ids,      /* [N]                     int64 */
    torch::Tensor draft_lp,       /* [N]                     float32 */
    torch::Tensor target_probs,   /* [N, V]                  float32 */
    float temperature,
    uint32_t seed
) {
    TORCH_CHECK(path_nodes.device().is_cuda());
    TORCH_CHECK(path_nodes.is_contiguous());

    int num_paths = path_nodes.size(0);
    int max_depth = path_nodes.size(1);
    int V         = target_probs.size(1);

    auto device = path_nodes.device();
    auto accepted_lengths = torch::zeros({num_paths}, device.options().dtype(torch::kInt32));
    auto accepted_tokens  = torch::zeros({num_paths, max_depth + 1},
                                          device.options().dtype(torch::kInt64));
    auto bonus_tokens     = torch::zeros({num_paths}, device.options().dtype(torch::kInt64));

    auto stream = at::cuda::getCurrentCUDAStream(device.index());
    launch_speculative_accept(
        path_nodes.data_ptr<int32_t>(),
        path_lengths.data_ptr<int32_t>(),
        token_ids.contiguous().data_ptr<int64_t>(),
        draft_lp.contiguous().data_ptr<float>(),
        target_probs.contiguous().data_ptr<float>(),
        num_paths, max_depth, V, temperature, seed,
        accepted_lengths.data_ptr<int32_t>(),
        accepted_tokens.data_ptr<int64_t>(),
        bonus_tokens.data_ptr<int64_t>(),
        stream.stream()
    );
    return {accepted_lengths, accepted_tokens, bonus_tokens};
}


/* ── Kernel 3: advance context ───────────────────────────────────────────── */

void advance_context_cuda(
    torch::Tensor context,     /* [L + k] pre-allocated, in-place */
    torch::Tensor new_tokens,  /* [k] */
    int L
) {
    TORCH_CHECK(context.device().is_cuda());
    TORCH_CHECK(context.dtype() == torch::kInt64);
    int k = new_tokens.size(0);
    auto stream = at::cuda::getCurrentCUDAStream(context.device().index());
    launch_advance_context(
        context.data_ptr<int64_t>(),
        new_tokens.contiguous().data_ptr<int64_t>(),
        L, k,
        stream.stream()
    );
}


/* ── CudaRingBuffer class ────────────────────────────────────────────────── */

class CudaRingBuffer {
public:
    CudaRingBuffer(int capacity, int max_tree_nodes, int max_context_len, int device_idx)
        : capacity_(capacity),
          max_tree_nodes_(max_tree_nodes),
          max_context_len_(max_context_len),
          device_idx_(device_idx),
          ring_ptr_(nullptr),
          opened_via_ipc_(false)
    {
        cudaSetDevice(device_idx);
        check_cuda(
            cuda_ring_alloc(&ring_ptr_, capacity, max_tree_nodes, max_context_len),
            "cuda_ring_alloc"
        );
        /* Allocate a device int for success flags */
        check_cuda(cudaMalloc(&d_success_, sizeof(int)), "malloc d_success");
        /* Scalars for pull output */
        check_cuda(cudaMalloc(&d_num_nodes_, sizeof(int32_t)), "malloc d_num_nodes");
        check_cuda(cudaMalloc(&d_ctx_len_,   sizeof(int32_t)), "malloc d_ctx_len");
    }

    ~CudaRingBuffer() {
        if (ring_ptr_) {
            if (opened_via_ipc_) cuda_ring_close_ipc_handle(ring_ptr_);
            else                  cuda_ring_free(ring_ptr_);
        }
        if (d_success_)   cudaFree(d_success_);
        if (d_num_nodes_) cudaFree(d_num_nodes_);
        if (d_ctx_len_)   cudaFree(d_ctx_len_);
    }

    /* ── Get serialised IPC handle (64 bytes) as a Python bytes object ── */
    py::bytes get_ipc_handle() {
        uint8_t buf[64];
        check_cuda(cuda_ring_get_ipc_handle(ring_ptr_, buf), "get_ipc_handle");
        return py::bytes(reinterpret_cast<char*>(buf), 64);
    }

    /* ── Open an IPC handle received from another process ─────────────── */
    static CudaRingBuffer open_from_ipc(
        py::bytes handle_bytes,
        int capacity, int max_tree_nodes, int max_context_len, int device_idx
    ) {
        CudaRingBuffer rb(capacity, max_tree_nodes, max_context_len, device_idx);
        /* Free the freshly allocated memory — we're going to use the IPC ptr instead */
        cuda_ring_free(rb.ring_ptr_);

        std::string h = handle_bytes;
        check_cuda(
            cuda_ring_open_ipc_handle(
                reinterpret_cast<const uint8_t*>(h.data()),
                &rb.ring_ptr_
            ),
            "open_ipc_handle"
        );
        rb.opened_via_ipc_ = true;
        return rb;
    }

    /* ── Push a token tree (all tensors must be on the same CUDA device) ─ */
    bool push(
        torch::Tensor token_ids,    /* [N] int64 */
        torch::Tensor parent_ids,   /* [N] int32 */
        torch::Tensor draft_lp,     /* [N] float32 */
        torch::Tensor context_ids   /* [L] int64 */
    ) {
        int N = token_ids.size(0);
        int L = context_ids.size(0);
        cudaSetDevice(device_idx_);

        auto stream = at::cuda::getCurrentCUDAStream(device_idx_);
        check_cuda(
            cuda_ring_push(
                ring_ptr_, capacity_, max_tree_nodes_, max_context_len_,
                token_ids.contiguous().data_ptr<int64_t>(),
                parent_ids.contiguous().data_ptr<int32_t>(),
                draft_lp.contiguous().data_ptr<float>(),
                context_ids.contiguous().data_ptr<int64_t>(),
                N, L, d_success_, stream.stream()
            ),
            "cuda_ring_push"
        );

        int h_success;
        cudaMemcpy(&h_success, d_success_, sizeof(int), cudaMemcpyDeviceToHost);
        return h_success == 1;
    }

    /* ── Pull a token tree (returns dict or None) ─────────────────────── */
    py::object pull() {
        cudaSetDevice(device_idx_);
        auto stream = at::cuda::getCurrentCUDAStream(device_idx_);
        auto opts   = torch::TensorOptions().device(
                          torch::Device(torch::kCUDA, device_idx_));

        auto out_tok = torch::empty({max_tree_nodes_}, opts.dtype(torch::kInt64));
        auto out_par = torch::empty({max_tree_nodes_}, opts.dtype(torch::kInt32));
        auto out_lp  = torch::empty({max_tree_nodes_}, opts.dtype(torch::kFloat32));
        auto out_ctx = torch::empty({max_context_len_}, opts.dtype(torch::kInt64));

        check_cuda(
            cuda_ring_pull(
                ring_ptr_, capacity_, max_tree_nodes_, max_context_len_,
                out_tok.data_ptr<int64_t>(),
                out_par.data_ptr<int32_t>(),
                out_lp.data_ptr<float>(),
                out_ctx.data_ptr<int64_t>(),
                d_num_nodes_, d_ctx_len_,
                d_success_, stream.stream()
            ),
            "cuda_ring_pull"
        );

        cudaStreamSynchronize(stream.stream());

        int h_success;
        cudaMemcpy(&h_success, d_success_, sizeof(int), cudaMemcpyDeviceToHost);
        if (!h_success) return py::none();

        int32_t nn, cl;
        cudaMemcpy(&nn, d_num_nodes_, sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(&cl, d_ctx_len_,   sizeof(int32_t), cudaMemcpyDeviceToHost);

        py::dict result;
        result["token_ids"]       = out_tok.slice(0, 0, nn);
        result["parent_ids"]      = out_par.slice(0, 0, nn);
        result["draft_log_probs"] = out_lp.slice(0, 0, nn);
        result["context_ids"]     = out_ctx.slice(0, 0, cl);
        return result;
    }

private:
    int    capacity_, max_tree_nodes_, max_context_len_, device_idx_;
    void*  ring_ptr_;
    bool   opened_via_ipc_;
    int*   d_success_;
    int32_t* d_num_nodes_;
    int32_t* d_ctx_len_;
};


/* ── pybind11 module ─────────────────────────────────────────────────────── */

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "CUDA kernels for Async Speculative Decoding";

    m.def("build_ancestor_mask", &build_ancestor_mask,
          "Build [N,N] tree ancestor mask on GPU",
          py::arg("parent_ids"));

    m.def("speculative_accept", &speculative_accept_cuda,
          "Parallel speculative acceptance over tree paths",
          py::arg("path_nodes"), py::arg("path_lengths"),
          py::arg("token_ids"),  py::arg("draft_lp"),
          py::arg("target_probs"), py::arg("temperature"), py::arg("seed"));

    m.def("advance_context", &advance_context_cuda,
          "In-place GPU context append (no torch.cat host copy)",
          py::arg("context"), py::arg("new_tokens"), py::arg("L"));

    py::class_<CudaRingBuffer>(m, "CudaRingBuffer")
        .def(py::init<int, int, int, int>(),
             py::arg("capacity"), py::arg("max_tree_nodes"),
             py::arg("max_context_len"), py::arg("device_idx"))
        .def("get_ipc_handle", &CudaRingBuffer::get_ipc_handle)
        .def_static("open_from_ipc", &CudaRingBuffer::open_from_ipc,
                    py::arg("handle_bytes"), py::arg("capacity"),
                    py::arg("max_tree_nodes"), py::arg("max_context_len"),
                    py::arg("device_idx"))
        .def("push", &CudaRingBuffer::push,
             py::arg("token_ids"), py::arg("parent_ids"),
             py::arg("draft_lp"), py::arg("context_ids"))
        .def("pull", &CudaRingBuffer::pull);
}
