"""Triton implementation of Fused Add + LayerNorm.
Type: Normalization, Fused, FusedAddNorm
Description: Fused residual add and layer normalization, common in transformers
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def fused_add_layernorm_kernel(
    X,  # Input pointer
    Residual,  # Residual pointer
    Y,  # Output pointer
    W,  # Weight (gamma) pointer
    B,  # Bias (beta) pointer
    stride,  # Row stride
    N,  # Number of columns
    eps,  # Epsilon
    BLOCK_SIZE: tl.constexpr,
):
    """Fused residual add + LayerNorm: y = LayerNorm(x + residual)."""
    row = tl.program_id(0)
    
    # Point to the row
    X += row * stride
    Residual += row * stride
    Y += row * stride
    
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    
    # Load and add
    x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
    residual = tl.load(Residual + cols, mask=mask, other=0.0).to(tl.float32)
    x = x + residual
    
    # Compute mean
    mean = tl.sum(x, axis=0) / N
    
    # Compute variance
    x_centered = x - mean
    var = tl.sum(x_centered * x_centered, axis=0) / N
    
    # Compute inverse std
    rstd = libdevice.rsqrt(var + eps)
    
    # Normalize
    x_norm = x_centered * rstd
    
    # Apply affine transform
    w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(B + cols, mask=mask, other=0.0).to(tl.float32)
    y = x_norm * w + b
    
    tl.store(Y + cols, y.to(X.dtype.element_ty), mask=mask)


@triton.jit
def fused_add_rmsnorm_kernel(
    X,  # Input pointer
    Residual,  # Residual pointer
    Y,  # Output pointer
    W,  # Weight pointer
    stride,  # Row stride
    N,  # Number of columns
    eps,  # Epsilon
    BLOCK_SIZE: tl.constexpr,
):
    """Fused residual add + RMSNorm: y = RMSNorm(x + residual)."""
    row = tl.program_id(0)
    
    X += row * stride
    Residual += row * stride
    Y += row * stride
    
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    
    # Load and add
    x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
    residual = tl.load(Residual + cols, mask=mask, other=0.0).to(tl.float32)
    x = x + residual
    
    # Compute RMS
    rms = tl.sum(x * x, axis=0) / N
    rstd = libdevice.rsqrt(rms + eps)
    
    # Normalize and scale
    w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
    y = x * rstd * w
    
    tl.store(Y + cols, y.to(X.dtype.element_ty), mask=mask)


def fused_add_layernorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Fused residual add + LayerNorm using Triton.
    
    Args:
        x: Input tensor of shape (..., N)
        residual: Residual tensor of same shape
        weight: Gamma of shape (N,)
        bias: Beta of shape (N,)
        eps: Epsilon for numerical stability
        
    Returns:
        LayerNorm(x + residual)
    """
    assert x.shape == residual.shape
    
    x_shape = x.shape
    x_2d = x.view(-1, x_shape[-1])
    residual_2d = residual.view(-1, x_shape[-1])
    M, N = x_2d.shape
    
    output = torch.empty_like(x_2d)
    
    BLOCK_SIZE = triton.next_power_of_2(N)
    BLOCK_SIZE = max(BLOCK_SIZE, 128)
    BLOCK_SIZE = min(BLOCK_SIZE, 8192)
    
    fused_add_layernorm_kernel[(M,)](
        x_2d,
        residual_2d,
        output,
        weight,
        bias,
        x_2d.stride(0),
        N,
        eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    return output.view(x_shape)


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused residual add + RMSNorm using Triton.
    
    Args:
        x: Input tensor of shape (..., N)
        residual: Residual tensor of same shape
        weight: Scale weight of shape (N,)
        eps: Epsilon for numerical stability
        
    Returns:
        RMSNorm(x + residual)
    """
    assert x.shape == residual.shape
    
    x_shape = x.shape
    x_2d = x.view(-1, x_shape[-1])
    residual_2d = residual.view(-1, x_shape[-1])
    M, N = x_2d.shape
    
    output = torch.empty_like(x_2d)
    
    BLOCK_SIZE = triton.next_power_of_2(N)
    BLOCK_SIZE = max(BLOCK_SIZE, 128)
    BLOCK_SIZE = min(BLOCK_SIZE, 8192)
    
    fused_add_rmsnorm_kernel[(M,)](
        x_2d,
        residual_2d,
        output,
        weight,
        x_2d.stride(0),
        N,
        eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    return output.view(x_shape)
