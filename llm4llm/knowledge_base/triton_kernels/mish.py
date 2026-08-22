"""Triton implementation of Mish activation.
Type: Activation, Mish
Description: Mish(x) = x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def mish_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Element-wise Mish activation.
    
    Mish(x) = x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
    
    For numerical stability:
    - When x > 20: softplus(x) ≈ x, so Mish(x) ≈ x * tanh(x) ≈ x
    - When x < -20: exp(x) ≈ 0, so Mish(x) ≈ 0
    """
    pid = tl.program_id(0)
    
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    
    # Compute softplus with numerical stability
    # softplus(x) = log(1 + exp(x))
    # For large x: softplus(x) ≈ x
    # For small x: use log1p for better precision
    
    # Threshold for switching to approximation
    threshold = 20.0
    
    # Compute exp(x) with clamping for stability
    x_clamped = tl.minimum(x, threshold)
    exp_x = tl.math.exp(x_clamped)
    
    # softplus = log(1 + exp(x))
    # For large x, use x directly
    softplus = tl.where(x > threshold, x, tl.math.log(1.0 + exp_x))
    
    # tanh(softplus) using libdevice
    tanh_softplus = libdevice.tanh(softplus)
    
    # Mish = x * tanh(softplus(x))
    y = x * tanh_softplus
    
    tl.store(y_ptr + offsets, y.to(x_ptr.dtype.element_ty), mask=mask)


@triton.jit
def swish_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    beta,  # Swish parameter (beta=1 is SiLU)
    BLOCK_SIZE: tl.constexpr,
):
    """Element-wise Swish activation.
    
    Swish(x) = x * sigmoid(beta * x)
    When beta=1, this is equivalent to SiLU.
    """
    pid = tl.program_id(0)
    
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Swish = x * sigmoid(beta * x)
    # Cast to float32 for sigmoid
    x_fp32 = x.to(tl.float32)
    sigmoid_val = tl.sigmoid(beta * x_fp32)
    y = x_fp32 * sigmoid_val
    
    tl.store(y_ptr + offsets, y.to(x.dtype), mask=mask)


def mish(x: torch.Tensor) -> torch.Tensor:
    """Apply Mish activation using Triton.
    
    Args:
        x: Input tensor
        
    Returns:
        Mish output of same shape
    """
    output = torch.empty_like(x)
    n_elements = x.numel()
    
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    
    mish_kernel[grid](
        x.view(-1),
        output.view(-1),
        n_elements,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    return output


def swish(x: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """Apply Swish activation using Triton.
    
    Args:
        x: Input tensor
        beta: Swish parameter (default 1.0 = SiLU)
        
    Returns:
        Swish output of same shape
    """
    output = torch.empty_like(x)
    n_elements = x.numel()
    
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    
    swish_kernel[grid](
        x.view(-1),
        output.view(-1),
        n_elements,
        beta,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    return output
