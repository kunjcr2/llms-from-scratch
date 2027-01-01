"""Row-wise Triton softmax for two-dimensional CUDA tensors."""

import torch
import triton
import triton.language as tl


@triton.jit
def row_softmax_kernel(x_ptr, out_ptr, row_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(axis=0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    valid = cols < n_cols

    # Masked lanes contribute zero to the sum after exponentiation.
    values = tl.load(
        x_ptr + row * row_stride + cols, mask=valid, other=-float("inf")
    ).to(tl.float32)
    shifted = values - tl.max(values, axis=0)
    numerators = tl.exp(shifted)
    result = numerators / tl.sum(numerators, axis=0)

    # Output rows are packed even when input rows have padding.
    tl.store(out_ptr + row * n_cols + cols, result, mask=valid)


def solve(x: torch.Tensor, out: torch.Tensor) -> None:
    """Write softmax over the columns of x into a preallocated CUDA tensor."""
    if x.ndim != 2 or x.shape[1] == 0:
        raise ValueError("x must be a nonempty-width matrix")
    if x.shape != out.shape or x.device != out.device or x.dtype != out.dtype:
        raise ValueError("x and out must have matching shape, device, and dtype")
    if not x.is_cuda or x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("x must be a supported CUDA tensor")
    if x.stride(1) != 1 or not out.is_contiguous():
        raise ValueError("input columns and output must be contiguous")

    n_rows, n_cols = x.shape
    if n_cols > 65_536:
        raise ValueError("row width exceeds the supported limit")
    if n_rows == 0:
        return

    kernel_x = x
    kernel_out = out
    with torch.cuda.device(x.device):
        if x.dtype == torch.bfloat16:
            kernel_x = x.to(torch.float32)
            kernel_out = torch.empty(x.shape, device=x.device, dtype=torch.float32)

        row_softmax_kernel[(n_rows,)](
            kernel_x,
            kernel_out,
            kernel_x.stride(0),
            n_cols,
            BLOCK_SIZE=triton.next_power_of_2(n_cols),
        )
        if kernel_out is not out:
            out.copy_(kernel_out)
