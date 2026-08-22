# TileLang 0.1.7 API Reference

## Overview

TileLang is a DSL for writing high-performance GPU kernels with automatic memory management and tiling optimizations.

## Common Patterns

### Basic Kernel Structure

```python
import tilelang
from tilelang import Kernel, T

@tilelang.jit
def my_kernel(
    A: T.Buffer((M, K), "float16"),
    B: T.Buffer((K, N), "float16"),
    C: T.Buffer((M, N), "float16"),
):
    # Kernel body
    for i, j in T.grid(M, N):
        acc = T.float32(0)
        for k in range(K):
            acc += T.cast(A[i, k], "float32") * T.cast(B[k, j], "float32")
        C[i, j] = T.cast(acc, "float16")
```

### Tiled Matrix Multiplication

```python
@tilelang.jit
def matmul_tiled(
    A: T.Buffer((M, K), "float16"),
    B: T.Buffer((K, N), "float16"),
    C: T.Buffer((M, N), "float16"),
    BLOCK_M: T.constexpr = 64,
    BLOCK_N: T.constexpr = 64,
    BLOCK_K: T.constexpr = 32,
):
    # Thread block indices
    bm = T.program_id(0)
    bn = T.program_id(1)
    
    # Shared memory tiles
    A_shared = T.alloc_shared((BLOCK_M, BLOCK_K), "float16")
    B_shared = T.alloc_shared((BLOCK_K, BLOCK_N), "float16")
    
    # Accumulator in registers
    C_local = T.alloc_local((BLOCK_M, BLOCK_N), "float32")
    T.fill(C_local, 0.0)
    
    # Main loop over K dimension
    for k_tile in range(0, K, BLOCK_K):
        # Cooperative load to shared memory
        T.copy(A[bm * BLOCK_M:, k_tile:], A_shared)
        T.copy(B[k_tile:, bn * BLOCK_N:], B_shared)
        T.sync_threads()
        
        # Compute
        T.gemm(A_shared, B_shared, C_local)
        T.sync_threads()
    
    # Write back
    T.copy(C_local, C[bm * BLOCK_M:, bn * BLOCK_N:])
```

### Memory Operations

```python
# Shared memory allocation
shared_buf = T.alloc_shared((SIZE_M, SIZE_N), dtype)

# Local/register memory
local_buf = T.alloc_local((SIZE,), dtype)

# Cooperative copy (async)
T.copy(src, dst)

# Synchronization
T.sync_threads()
T.sync_warp()
```

### Type Operations

```python
# Type casting
x_fp32 = T.cast(x_fp16, "float32")
x_fp16 = T.cast(x_fp32, "float16")

# Supported types
# "float16", "float32", "bfloat16", "int8", "int32"
```

### Grid Configuration

```python
# Get program/block ID
block_id = T.program_id(axis)  # axis: 0, 1, 2

# Launch kernel
kernel[grid_x, grid_y, grid_z](args...)
```

### Reduction Operations

```python
# Reduce along axis
sum_val = T.reduce_sum(tensor, axis=0)
max_val = T.reduce_max(tensor, axis=0)
```

## Integration with PyTorch

```python
import torch
import tilelang

@tilelang.jit
def my_tilelang_kernel(...):
    ...

class MyModule(torch.nn.Module):
    def forward(self, x):
        output = torch.empty_like(x)
        grid = (x.shape[0] // BLOCK_SIZE,)
        my_tilelang_kernel[grid](x, output)
        return output
```

## Version Info
- TileLang Version: 0.1.7.post2
- Requires: FP16 or BF16 precision
