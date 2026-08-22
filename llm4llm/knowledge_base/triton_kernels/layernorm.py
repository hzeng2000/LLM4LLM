"""Triton implementation of Layer Normalization.
Type: Normalization, LayerNorm
Description: Layer normalization for transformer models

NOTE on precision:
- We compute mean/variance in float32 for numerical stability
- This is standard practice even when input is float32 (prevents overflow/underflow)
- libdevice.rsqrt is used for the inverse std, which requires float32/float64
- The output is cast back to the input dtype
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def layernorm_kernel(
    X,  # Input pointer
    Y,  # Output pointer
    W,  # Weight (gamma) pointer
    B,  # Bias (beta) pointer
    stride,  # Row stride
    N,  # Number of columns (normalized dimension)
    eps,  # Epsilon for numerical stability
    BLOCK_SIZE: tl.constexpr,
):
    """Compute LayerNorm for a single row.
    
    LayerNorm(x) = (x - mean) / sqrt(var + eps) * weight + bias
    
    Note: 
    - We compute in float32 for numerical stability (standard practice)
    - libdevice.rsqrt requires float32/float64
    """
    row = tl.program_id(0)
    
    # Point to the row
    X += row * stride
    Y += row * stride
    
    # Load the row
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    
    # Always compute in float32 for stability (standard practice for normalization)
    x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
    
    # Compute mean
    mean = tl.sum(x, axis=0) / N
    
    # Compute variance
    x_centered = x - mean
    var = tl.sum(x_centered * x_centered, axis=0) / N
    
    # Compute inverse standard deviation using libdevice.rsqrt
    # libdevice.rsqrt requires float32/float64
    rstd = libdevice.rsqrt(var + eps)
    
    # Normalize
    x_norm = x_centered * rstd
    
    # Load weight and bias, apply affine transform
    w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(B + cols, mask=mask, other=0.0).to(tl.float32)
    y = x_norm * w + b
    
    # Store output - cast back to input dtype
    tl.store(Y + cols, y.to(X.dtype.element_ty), mask=mask)


@triton.jit
def layernorm_no_affine_kernel(
    X,  # Input pointer
    Y,  # Output pointer
    stride,  # Row stride
    N,  # Number of columns (normalized dimension)
    eps,  # Epsilon for numerical stability
    BLOCK_SIZE: tl.constexpr,
):
    """Compute LayerNorm without affine parameters.
    
    Note: We compute in float32 for numerical stability.
    """
    row = tl.program_id(0)
    
    X += row * stride
    Y += row * stride
    
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
    
    # Compute mean and variance
    mean = tl.sum(x, axis=0) / N
    x_centered = x - mean
    var = tl.sum(x_centered * x_centered, axis=0) / N
    rstd = libdevice.rsqrt(var + eps)
    
    # Normalize
    y = x_centered * rstd
    
    tl.store(Y + cols, y.to(X.dtype.element_ty), mask=mask)


def layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Apply Layer Normalization using Triton.
    
    Args:
        x: Input tensor of shape (..., N) where N is normalized dim
        weight: Gamma parameter of shape (N,)
        bias: Beta parameter of shape (N,)
        eps: Epsilon for numerical stability
        
    Returns:
        Normalized output of same shape as input
    """
    # Flatten all but last dim
    x_shape = x.shape
    x_2d = x.view(-1, x_shape[-1])
    M, N = x_2d.shape
    
    output = torch.empty_like(x_2d)
    
    BLOCK_SIZE = triton.next_power_of_2(N)
    BLOCK_SIZE = max(BLOCK_SIZE, 128)
    BLOCK_SIZE = min(BLOCK_SIZE, 8192)
    
    layernorm_kernel[(M,)](
        x_2d,
        output,
        weight,
        bias,
        x_2d.stride(0),
        N,
        eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    return output.view(x_shape)
