"""Triton implementation of GELU activation.
Type: Activation, GELU
Description: Gaussian Error Linear Unit activation

NOTE on precision:
- The approximate GELU uses libdevice.tanh which only supports float32/float64
- The exact GELU uses libdevice.erf which only supports float32/float64
- For float16/bfloat16 inputs, we must cast to float32 before calling libdevice functions
- For float32/float64 inputs, no cast is technically needed but we do it uniformly
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def gelu_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Element-wise GELU activation (approximate version).
    
    GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    
    Note: libdevice.tanh requires float32/float64.
    We cast to float32 for computation.
    """
    pid = tl.program_id(0)
    
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Cast to float32 for libdevice.tanh
    x_fp32 = x.to(tl.float32)
    
    # GELU approximate formula constants
    SQRT_2_OVER_PI = 0.7978845608028654  # sqrt(2/pi)
    COEFF = 0.044715
    
    # Compute inner = sqrt(2/pi) * (x + 0.044715 * x^3)
    x_cubed = x_fp32 * x_fp32 * x_fp32
    inner = SQRT_2_OVER_PI * (x_fp32 + COEFF * x_cubed)
    
    # tanh(inner) using libdevice
    tanh_inner = libdevice.tanh(inner)
    
    # GELU = 0.5 * x * (1 + tanh(inner))
    y = 0.5 * x_fp32 * (1.0 + tanh_inner)
    
    tl.store(y_ptr + offsets, y.to(x.dtype), mask=mask)


@triton.jit
def gelu_exact_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Element-wise GELU activation (exact version using erf).
    
    GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
    
    Note: libdevice.erf requires float32/float64.
    We cast to float32 for computation.
    """
    pid = tl.program_id(0)
    
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Cast to float32 for libdevice.erf
    x_fp32 = x.to(tl.float32)
    
    # GELU exact formula
    SQRT_2_INV = 0.7071067811865476  # 1/sqrt(2)
    
    # erf using libdevice
    erf_val = libdevice.erf(x_fp32 * SQRT_2_INV)
    
    # GELU = 0.5 * x * (1 + erf(x / sqrt(2)))
    y = 0.5 * x_fp32 * (1.0 + erf_val)
    
    tl.store(y_ptr + offsets, y.to(x.dtype), mask=mask)


def gelu(x: torch.Tensor, approximate: bool = True) -> torch.Tensor:
    """Apply GELU activation using Triton.
    
    Args:
        x: Input tensor
        approximate: Use tanh approximation (faster) or exact erf version
        
    Returns:
        GELU output of same shape
    """
    output = torch.empty_like(x)
    n_elements = x.numel()
    
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    
    if approximate:
        gelu_kernel[grid](
            x.view(-1),
            output.view(-1),
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
    else:
        gelu_exact_kernel[grid](
            x.view(-1),
            output.view(-1),
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
    
    return output
