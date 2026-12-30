"""Standalone Triton ReLU for contiguous FP32 CUDA vectors."""

import torch
import triton
import triton.language as tl


@triton.jit
def relu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(axis=0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offsets < n_elements
    values = tl.load(x_ptr + offsets, mask=valid, other=0.0)
    result = tl.maximum(values, 0.0, propagate_nan=tl.PropagateNan.ALL)
    tl.store(out_ptr + offsets, result, mask=valid)


def relu(x: torch.Tensor) -> torch.Tensor:
    """Return elementwise ReLU for a contiguous FP32 CUDA vector."""
    if x.ndim != 1 or not x.is_cuda or x.dtype != torch.float32:
        raise ValueError("x must be a one-dimensional FP32 CUDA tensor")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")

    out = torch.empty_like(x)
    n_elements = x.numel()
    if n_elements == 0:
        return out

    block_size = 1024
    grid = (triton.cdiv(n_elements, block_size),)
    with torch.cuda.device(x.device):
        relu_kernel[grid](x, out, n_elements, BLOCK_SIZE=block_size)
    return out


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("This example requires an NVIDIA GPU and CUDA-enabled PyTorch.")

    example = torch.tensor(
        [-3.0, 0.0, 5.0, float("nan")], device="cuda", dtype=torch.float32
    )
    result = relu(example)
    torch.testing.assert_close(result, torch.relu(example), equal_nan=True)
    for size in (0, 1024, 1025):
        values = torch.randn(size, device="cuda", dtype=torch.float32)
        torch.testing.assert_close(relu(values), torch.relu(values))

    print(f"ReLU example: {result.tolist()}")
    print("Standalone ReLU passed the PyTorch comparison checks.")
