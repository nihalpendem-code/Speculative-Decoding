"""
Build the CUDA extension:

    cd async_spec_decode
    python csrc/setup.py build_ext --inplace

Or for JIT compile at runtime (no build step):

    from torch.utils.cpp_extension import load
    cuda_ops = load(
        name="cuda_ops",
        sources=["csrc/ext.cpp", "csrc/kernels.cu", "csrc/cuda_ring.cu"],
        extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr",
                           "-gencode=arch=compute_80,code=sm_80"],  # A100
        verbose=True,
    )
"""

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# SM targets — add more as needed (86=RTX 3090, 89=RTX 4090, 90=H100)
CUDA_ARCH_FLAGS = [
    "-gencode=arch=compute_80,code=sm_80",   # A100
    "-gencode=arch=compute_86,code=sm_86",   # RTX 3090 / A6000
    "-gencode=arch=compute_89,code=sm_89",   # RTX 4090
    "-gencode=arch=compute_90,code=sm_90",   # H100
]

setup(
    name="cuda_ops",
    ext_modules=[
        CUDAExtension(
            name="cuda_ops",
            sources=[
                "csrc/ext.cpp",
                "csrc/kernels.cu",
                "csrc/cuda_ring.cu",
            ],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3",
                    "-std=c++17",
                    "--expt-relaxed-constexpr",   # needed for cuda::atomic in device code
                    "--expt-extended-lambda",
                    "--use_fast_math",
                    *CUDA_ARCH_FLAGS,
                ],
            },
            libraries=["cuda"],               # libcuda.so for IPC API
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
