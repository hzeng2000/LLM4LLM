# CUDA Kernel API Reference (PyTorch Extension)

## Common Pitfalls and Corrections

> **CRITICAL**: When generating CUDA kernels for PyTorch, use these correct patterns.

## PyTorch C++ Extension Patterns

### Header Includes

```cpp
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

// For FP16/BF16
#include <cuda_fp16.h>
#include <cuda_bf16.h>
```

### Kernel Launch Pattern

```cpp
// Correct pattern for kernel launch
template <typename scalar_t>
__global__ void my_kernel(
    const scalar_t* __restrict__ input,
    scalar_t* __restrict__ output,
    int64_t size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = input[idx] * 2.0f;
    }
}

torch::Tensor my_cuda_function(torch::Tensor input) {
    auto output = torch::empty_like(input);
    
    const int threads = 256;
    const int blocks = (input.numel() + threads - 1) / threads;
    
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16,
        input.scalar_type(), "my_kernel", [&] {
            my_kernel<scalar_t><<<blocks, threads>>>(
                input.data_ptr<scalar_t>(),
                output.data_ptr<scalar_t>(),
                input.numel()
            );
        }
    );
    
    return output;
}
```

### Common Errors and Fixes

| ❌ Incorrect | ✅ Correct |
|-------------|-----------|
| `input.data<float>()` | `input.data_ptr<float>()` |
| `cudaMalloc(...)` | Use `torch::empty()` instead |
| `cudaMemcpy(...)` | Use tensor operations |
| Missing `__restrict__` | Add `__restrict__` for optimization |
| `blockDim.x * blockIdx.x` | `blockIdx.x * blockDim.x` (order matters for readability) |

### Thread/Block Configuration

```cpp
// Good defaults
const int WARP_SIZE = 32;
const int MAX_THREADS = 1024;
const int PREFERRED_THREADS = 256;

// For 2D problems
dim3 threads(16, 16);  // 256 total
dim3 blocks(
    (width + threads.x - 1) / threads.x,
    (height + threads.y - 1) / threads.y
);
```

### Shared Memory Pattern

```cpp
template <typename scalar_t, int BLOCK_SIZE>
__global__ void reduce_kernel(const scalar_t* input, scalar_t* output, int n) {
    __shared__ scalar_t sdata[BLOCK_SIZE];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Load to shared memory
    sdata[tid] = (idx < n) ? input[idx] : 0;
    __syncthreads();
    
    // Reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
```

### Warp-Level Operations (CUDA 9.0+)

```cpp
// Warp shuffle for reduction
__device__ float warp_reduce_sum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// Warp-level ballot
unsigned mask = __ballot_sync(0xffffffff, predicate);
```

### FP16/BF16 Operations

```cpp
#include <cuda_fp16.h>
#include <cuda_bf16.h>

// For half precision
__device__ __forceinline__ half tanh_fp16(half x) {
    return __float2half(tanhf(__half2float(x)));
}

// For bfloat16
__device__ __forceinline__ __nv_bfloat16 tanh_bf16(__nv_bfloat16 x) {
    return __float2bfloat16(tanhf(__bfloat162float(x)));
}

// Using __hmul, __hadd for FP16
__device__ half silu_fp16(half x) {
    half one = __float2half(1.0f);
    half neg_x = __hneg(x);
    half exp_neg_x = hexp(neg_x);
    half sigmoid = __hdiv(one, __hadd(one, exp_neg_x));
    return __hmul(x, sigmoid);
}
```

### Memory Coalescing

```cpp
// ✅ Coalesced access (consecutive threads access consecutive memory)
int idx = blockIdx.x * blockDim.x + threadIdx.x;
output[idx] = input[idx];

// ❌ Strided access (bad for performance)
int idx = threadIdx.x * stride;  // Non-coalesced
```

### PyTorch Binding

```cpp
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &my_cuda_function, "My CUDA function forward");
    m.def("backward", &my_cuda_backward, "My CUDA function backward");
}
```

### Inline PTX (Advanced)

```cpp
// Inline assembly for special operations
__device__ __forceinline__ float fast_tanh(float x) {
    float result;
    asm("tanh.approx.f32 %0, %1;" : "=f"(result) : "f"(x));
    return result;
}
```

## Version Info
- CUDA Version: 12.8
- PyTorch Version: 2.9.0 (cu128)
- Compute Capability Target: 8.0+ (A100/A800)
