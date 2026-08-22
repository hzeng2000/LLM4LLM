"""Triton implementation of Tanh activation.
Type: Activation, Tanh
Description: Hyperbolic tangent activation function

NOTE on precision:
- libdevice.tanh only supports float32/float64, not float16/bfloat16
- For float16/bfloat16 inputs, we must cast to float32 before calling libdevice.tanh
- For float32/float64 inputs, no cast is needed but we do it uniformly for simplicity
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def tanh_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Element-wise tanh activation.
    
    Note: libdevice.tanh only supports float32/float64.
    For float16/bfloat16, we cast to float32 for computation.
    """
    pid = tl.program_id(0)
    
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # libdevice.tanh requires float32/float64
    # Cast to float32, compute tanh, cast back
    x_fp32 = x.to(tl.float32)
    y_fp32 = libdevice.tanh(x_fp32)
    
    tl.store(y_ptr + offsets, y_fp32.to(x.dtype), mask=mask)


@triton.jit
def tanh_backward_kernel(
    grad_output_ptr,
    output_ptr,
    grad_input_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Backward pass for tanh: grad_input = grad_output * (1 - output^2).
    
    This backward kernel does NOT require libdevice since it's just arithmetic.
    """
    pid = tl.program_id(0)
    
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    grad_output = tl.load(grad_output_ptr + offsets, mask=mask)
    output = tl.load(output_ptr + offsets, mask=mask)
    
    # dtanh/dx = 1 - tanh(x)^2
    # This is pure arithmetic, no precision cast needed for basic ops
    grad_input = grad_output * (1.0 - output * output)
    
    tl.store(grad_input_ptr + offsets, grad_input, mask=mask)


def tanh(x: torch.Tensor) -> torch.Tensor:
    """Apply tanh activation using Triton.
    
    Args:
        x: Input tensor
        
    Returns:
        Tanh output of same shape
    """
    output = torch.empty_like(x)
    n_elements = x.numel()
    
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    
    tanh_kernel[grid](
        x.view(-1),
        output.view(-1),
        n_elements,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    return output
