"""Triton implementation of SiLU activation (Swish).
Type: Activation, SiLU, Swish
Description: SiLU(x) = x * sigmoid(x), commonly used in MLP layers

NOTE on precision:
- tl.sigmoid internally uses tl.math.exp which only supports float32/float64
- For float16/bfloat16 inputs, we must cast to float32 before calling sigmoid
- For float32/float64 inputs, no cast is needed
"""

import torch
import triton
import triton.language as tl


@triton.jit
def silu_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Element-wise SiLU activation.
    
    SiLU(x) = x * sigmoid(x)
    
    Note: tl.sigmoid uses tl.math.exp internally, which requires float32/float64.
    We cast to float32 for computation and cast back to original dtype for output.
    """
    pid = tl.program_id(0)
    
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # SiLU: x * sigmoid(x)
    # tl.sigmoid uses tl.math.exp internally, which only supports float32/float64.
    # Cast to float32 for the sigmoid computation.
    x_fp32 = x.to(tl.float32)
    sigmoid_x = tl.sigmoid(x_fp32)
    result = x_fp32 * sigmoid_x
    
    # Cast back to original dtype
    tl.store(y_ptr + offsets, result.to(x.dtype), mask=mask)


@triton.jit
def silu_mul_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused SiLU(gate) * up, common in LLM MLP layers.
    
    Computes: SiLU(gate) * up = gate * sigmoid(gate) * up
    """
    pid = tl.program_id(0)
    
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    gate = tl.load(gate_ptr + offsets, mask=mask)
    up = tl.load(up_ptr + offsets, mask=mask)
    
    # SiLU(gate) * up
    # Cast to float32 for sigmoid (which uses exp internally)
    gate_fp32 = gate.to(tl.float32)
    gate_silu = gate_fp32 * tl.sigmoid(gate_fp32)
    result = gate_silu * up.to(tl.float32)
    
    tl.store(out_ptr + offsets, result.to(gate.dtype), mask=mask)


def silu(x: torch.Tensor) -> torch.Tensor:
    """Apply SiLU activation using Triton.
    
    Args:
        x: Input tensor
        
    Returns:
        SiLU output of same shape
    """
    output = torch.empty_like(x)
    n_elements = x.numel()
    
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    
    silu_kernel[grid](
        x.view(-1),
        output.view(-1),
        n_elements,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    return output


def silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused SiLU(gate) * up.
    
    Args:
        gate: Gate tensor from gate_proj
        up: Up tensor from up_proj
        
    Returns:
        Element-wise SiLU(gate) * up
    """
    assert gate.shape == up.shape
    output = torch.empty_like(gate)
    n_elements = gate.numel()
    
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    
    silu_mul_kernel[grid](
        gate.view(-1),
        up.view(-1),
        output.view(-1),
        n_elements,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    return output
