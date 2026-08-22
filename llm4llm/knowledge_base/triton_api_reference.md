# Triton 3.5.0 API Reference

## Common Pitfalls and Corrections

> **CRITICAL**: LLMs often generate incorrect API calls. Use the correct patterns below.

### Math Functions

| ❌ Incorrect | ✅ Correct |
|-------------|-----------|
| `tl.language.tanh(x)` | `tl.math.tanh(x)` |
| `tl.language.exp(x)` | `tl.math.exp(x)` |
| `tl.language.log(x)` | `tl.math.log(x)` |
| `tl.language.sqrt(x)` | `tl.math.sqrt(x)` |
| `x.tanh()` | `tl.math.tanh(x)` |
| `x.exp()` | `tl.math.exp(x)` |
| `triton.language.tanh` | `tl.math.tanh` |

### libdevice Functions (for special functions)

> **CRITICAL**: Only the direct import pattern works! `tl.extra.libdevice.xxx` does NOT work.

> **WARNING**: libdevice functions only support `float32` and `float64`. For `float16`/`bfloat16` inputs, you MUST cast to float32 first!

```python
# Required import (at module level, not inside kernel)
from triton.language.extra import libdevice

# For float32/float64 inputs - direct call works
result = libdevice.tanh(x)

# For float16/bfloat16 inputs - MUST cast to float32 first!
x_fp32 = x.to(tl.float32)
result_fp32 = libdevice.tanh(x_fp32)
result = result_fp32.to(x.dtype)  # Cast back to original dtype
```

### Memory Operations

```python
# Load with mask (essential for boundary handling)
data = tl.load(ptr + offsets, mask=mask, other=0.0)

# Store with mask
tl.store(ptr + offsets, data, mask=mask)

# Atomic operations
tl.atomic_add(ptr, value)
tl.atomic_max(ptr, value)
```

### Reduction Operations

```python
# Correct reduction syntax
sum_val = tl.sum(x, axis=0)
max_val = tl.max(x, axis=0)
min_val = tl.min(x, axis=0)

# argmax returns index
idx = tl.argmax(x, axis=0)
```

### Matrix Operations

```python
# Dot product (requires proper shapes)
# a: (M, K), b: (K, N) -> c: (M, N)
c = tl.dot(a, b)

# With accumulator
acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
acc += tl.dot(a, b)
```

### Program ID and Grid

```python
pid = tl.program_id(axis=0)      # Get block ID
num_pids = tl.num_programs(axis=0)  # Get grid size

# Common 2D decomposition
pid_m = pid // num_pid_n
pid_n = pid % num_pid_n
```

### Type Casting

```python
# Cast to specific type
x_fp32 = x.to(tl.float32)
x_fp16 = x.to(tl.float16)
x_bf16 = x.to(tl.bfloat16)

# Get element type from pointer
dtype = ptr.dtype.element_ty
```

### Common Patterns

#### SiLU Activation
```python
@triton.jit
def silu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    x = tl.load(x_ptr + offsets, mask=mask)
    # SiLU = x * sigmoid(x)
    sigmoid_x = tl.sigmoid(x)  # or: 1.0 / (1.0 + tl.math.exp(-x))
    result = x * sigmoid_x
    tl.store(out_ptr + offsets, result, mask=mask)
```

#### RMSNorm
```python
@triton.jit
def rmsnorm_kernel(x_ptr, weight_ptr, out_ptr, n_cols, eps, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols
    
    x = tl.load(x_ptr + row_idx * n_cols + col_offsets, mask=mask, other=0.0)
    w = tl.load(weight_ptr + col_offsets, mask=mask, other=0.0)
    
    # RMS = sqrt(mean(x^2) + eps)
    x_sq = x * x
    mean_sq = tl.sum(x_sq, axis=0) / n_cols
    rms = tl.math.rsqrt(mean_sq + eps)
    
    out = x * rms * w
    tl.store(out_ptr + row_idx * n_cols + col_offsets, out, mask=mask)
```

## Version Info
- Triton Version: 3.5.0
- CUDA Version: 12.8
- PyTorch Version: 2.9.0
