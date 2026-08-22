"""Triton implementation of Softmax.
Type: Activation, Softmax
Description: Row-wise softmax for attention scores
"""

import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(
    input_ptr,
    output_ptr,
    input_row_stride,
    output_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute softmax for a single row."""
    row_idx = tl.program_id(0)
    
    # Point to the row
    row_start_ptr = input_ptr + row_idx * input_row_stride
    out_start_ptr = output_ptr + row_idx * output_row_stride
    
    # Load the row
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols
    row = tl.load(row_start_ptr + col_offsets, mask=mask, other=-float("inf"))
    
    # Compute max for numerical stability
    row_max = tl.max(row, axis=0)
    
    # Subtract max and exp
    row = row - row_max
    numerator = tl.exp(row)
    
    # Sum for denominator
    denominator = tl.sum(numerator, axis=0)
    
    # Compute softmax
    result = numerator / denominator
    
    # Store
    tl.store(out_start_ptr + col_offsets, result, mask=mask)


def softmax(x: torch.Tensor) -> torch.Tensor:
    """Apply row-wise softmax using Triton.
    
    Args:
        x: Input tensor of shape (M, N)
        
    Returns:
        Softmax output of same shape
    """
    n_rows, n_cols = x.shape
    output = torch.empty_like(x)
    
    # Determine block size
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    BLOCK_SIZE = min(BLOCK_SIZE, 4096)  # Limit for memory
    
    # Launch kernel
    softmax_kernel[(n_rows,)](
        x,
        output,
        x.stride(0),
        output.stride(0),
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    return output
