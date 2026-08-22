"""Triton implementation of Batch Normalization (inference mode).
Type: Normalization, BatchNorm
Description: Batch normalization using running statistics for inference
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def batchnorm_inference_kernel(
    X,  # Input pointer [N, C, *spatial]
    Y,  # Output pointer
    running_mean,  # Running mean [C]
    running_var,  # Running variance [C]
    weight,  # Gamma [C]
    bias,  # Beta [C]
    N,  # Batch size
    C,  # Number of channels
    spatial_size,  # Product of spatial dimensions
    eps,  # Epsilon
    BLOCK_SIZE: tl.constexpr,
):
    """BatchNorm inference: y = (x - mean) / sqrt(var + eps) * weight + bias."""
    # Each program handles one channel across all spatial locations
    pid = tl.program_id(0)
    
    # Decompose pid into batch and spatial indices
    batch_idx = pid // spatial_size
    spatial_idx = pid % spatial_size
    
    # Load channel-wise statistics (broadcast across batch and spatial)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < C
    
    mean = tl.load(running_mean + offsets, mask=mask, other=0.0)
    var = tl.load(running_var + offsets, mask=mask, other=1.0)
    gamma = tl.load(weight + offsets, mask=mask, other=1.0)
    beta = tl.load(bias + offsets, mask=mask, other=0.0)
    
    # Compute inverse std
    inv_std = libdevice.rsqrt(var + eps)
    
    # Load input at this (batch, spatial) location
    base_ptr = X + batch_idx * C * spatial_size + spatial_idx
    x = tl.load(base_ptr + offsets * spatial_size, mask=mask, other=0.0)
    
    # Normalize
    x_norm = (x - mean) * inv_std
    y = x_norm * gamma + beta
    
    # Store output
    out_ptr = Y + batch_idx * C * spatial_size + spatial_idx
    tl.store(out_ptr + offsets * spatial_size, y, mask=mask)


@triton.jit
def batchnorm_1d_inference_kernel(
    X,  # Input [N, C]
    Y,  # Output [N, C]
    running_mean,  # [C]
    running_var,  # [C]
    weight,  # [C]
    bias,  # [C]
    N,  # Batch size
    C,  # Features
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """BatchNorm1d inference for 2D input."""
    row = tl.program_id(0)  # batch index
    
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < C
    
    # Load statistics
    mean = tl.load(running_mean + cols, mask=mask, other=0.0)
    var = tl.load(running_var + cols, mask=mask, other=1.0)
    gamma = tl.load(weight + cols, mask=mask, other=1.0)
    beta = tl.load(bias + cols, mask=mask, other=0.0)
    
    inv_std = libdevice.rsqrt(var + eps)
    
    # Load input row
    x = tl.load(X + row * C + cols, mask=mask, other=0.0)
    
    # Normalize and affine
    y = (x - mean) * inv_std * gamma + beta
    
    tl.store(Y + row * C + cols, y, mask=mask)


def batchnorm_inference(
    x: torch.Tensor,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Apply BatchNorm in inference mode using Triton.
    
    Args:
        x: Input of shape (N, C) or (N, C, *spatial)
        running_mean: Running mean of shape (C,)
        running_var: Running variance of shape (C,)
        weight: Gamma of shape (C,)
        bias: Beta of shape (C,)
        eps: Epsilon for numerical stability
        
    Returns:
        Normalized output of same shape
    """
    if x.dim() == 2:
        # BatchNorm1d case
        N, C = x.shape
        output = torch.empty_like(x)
        
        BLOCK_SIZE = triton.next_power_of_2(C)
        BLOCK_SIZE = min(BLOCK_SIZE, 4096)
        
        batchnorm_1d_inference_kernel[(N,)](
            x,
            output,
            running_mean,
            running_var,
            weight,
            bias,
            N,
            C,
            eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return output
    else:
        # For higher dims, use PyTorch's functional as fallback
        # (Triton 2D/3D BatchNorm requires more complex kernel)
        return torch.nn.functional.batch_norm(
            x, running_mean, running_var, weight, bias,
            training=False, eps=eps,
        )
