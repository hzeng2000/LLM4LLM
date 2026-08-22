"""Triton implementation of RMSNorm.
Type: Normalization, RMSNorm
Description: Root Mean Square Layer Normalization

NOTE on precision:
- We compute in float32 for numerical stability (standard practice)
- libdevice.rsqrt requires float32/float64
- The output is cast back to the input dtype
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def rms_norm_kernel(
    X, Y, W,
    stride,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute RMSNorm for a single row.
    
    RMSNorm(x) = x / sqrt(mean(x^2) + eps) * weight
    
    Note:
    - We compute in float32 for numerical stability (standard practice)
    - libdevice.rsqrt requires float32/float64
    """
    row = tl.program_id(0)
    X += row * stride
    Y += row * stride
    
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    
    # Always compute in float32 for stability
    x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
    
    # Compute RMS
    var = tl.sum(x * x, axis=0) / N
    
    # libdevice.rsqrt requires float32/float64
    rsqrt = libdevice.rsqrt(var + eps)
    
    w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
    y = x * rsqrt * w
    
    # Cast back to input dtype
    tl.store(Y + cols, y.to(X.dtype.element_ty), mask=mask)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Apply RMSNorm using Triton.
    
    Args:
        x: Input tensor of shape (M, N)
        weight: Scale weight of shape (N,)
        eps: Epsilon for numerical stability
        
    Returns:
        Normalized output of same shape
    """
    M, N = x.shape
    y = torch.empty_like(x)
    BLOCK_SIZE = triton.next_power_of_2(N)
    BLOCK_SIZE = min(BLOCK_SIZE, 8192)
    
    rms_norm_kernel[(M,)](
        x, y, weight,
        x.stride(0),
        N, eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return y
