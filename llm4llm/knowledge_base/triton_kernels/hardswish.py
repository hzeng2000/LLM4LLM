"""Triton implementation of HardSwish and HardSigmoid activations.
Type: Activation, HardSwish, HardSigmoid
Description: Efficient hardware-friendly activation functions used in MobileNetV3

NOTE on precision:
- These activations use ONLY basic arithmetic (add, mul, clamp)
- NO libdevice functions are used, so NO precision casting is required
- Works directly with any precision (float16, bfloat16, float32, float64)
"""

import torch
import triton
import triton.language as tl


@triton.jit
def hardsigmoid_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Element-wise HardSigmoid activation.
    
    HardSigmoid(x) = clamp((x + 3) / 6, 0, 1)
    
    Note: This uses only basic arithmetic, no libdevice functions.
    Works directly with any precision without casting.
    """
    pid = tl.program_id(0)
    
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # HardSigmoid: clamp((x + 3) / 6, 0, 1)
    # No precision cast needed - pure arithmetic
    y = (x + 3.0) / 6.0
    y = tl.maximum(y, 0.0)
    y = tl.minimum(y, 1.0)
    
    tl.store(y_ptr + offsets, y, mask=mask)


@triton.jit
def hardswish_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Element-wise HardSwish activation.
    
    HardSwish(x) = x * HardSigmoid(x) = x * clamp((x + 3) / 6, 0, 1)
    
    Note: This uses only basic arithmetic, no libdevice functions.
    Works directly with any precision without casting.
    """
    pid = tl.program_id(0)
    
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # HardSigmoid part
    hsigmoid = (x + 3.0) / 6.0
    hsigmoid = tl.maximum(hsigmoid, 0.0)
    hsigmoid = tl.minimum(hsigmoid, 1.0)
    
    # HardSwish = x * HardSigmoid(x)
    y = x * hsigmoid
    
    tl.store(y_ptr + offsets, y, mask=mask)


@triton.jit
def hardtanh_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    min_val,
    max_val,
    BLOCK_SIZE: tl.constexpr,
):
    """Element-wise HardTanh activation.
    
    HardTanh(x) = clamp(x, min_val, max_val)
    
    Note: This uses only basic arithmetic, no libdevice functions.
    Works directly with any precision without casting.
    """
    pid = tl.program_id(0)
    
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Clamp to [min_val, max_val]
    y = tl.maximum(x, min_val)
    y = tl.minimum(y, max_val)
    
    tl.store(y_ptr + offsets, y, mask=mask)


def hardswish(x: torch.Tensor) -> torch.Tensor:
    """Apply HardSwish activation using Triton.
    
    Args:
        x: Input tensor
        
    Returns:
        HardSwish output of same shape
    """
    output = torch.empty_like(x)
    n_elements = x.numel()
    
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    
    hardswish_kernel[grid](
        x.view(-1),
        output.view(-1),
        n_elements,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    return output


def hardsigmoid(x: torch.Tensor) -> torch.Tensor:
    """Apply HardSigmoid activation using Triton.
    
    Args:
        x: Input tensor
        
    Returns:
        HardSigmoid output of same shape
    """
    output = torch.empty_like(x)
    n_elements = x.numel()
    
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    
    hardsigmoid_kernel[grid](
        x.view(-1),
        output.view(-1),
        n_elements,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    return output


def hardtanh(x: torch.Tensor, min_val: float = -1.0, max_val: float = 1.0) -> torch.Tensor:
    """Apply HardTanh activation using Triton.
    
    Args:
        x: Input tensor
        min_val: Minimum value
        max_val: Maximum value
        
    Returns:
        HardTanh output of same shape
    """
    output = torch.empty_like(x)
    n_elements = x.numel()
    
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    
    hardtanh_kernel[grid](
        x.view(-1),
        output.view(-1),
        n_elements,
        min_val,
        max_val,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    return output
