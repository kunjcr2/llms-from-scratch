"""Triton Lecture 2 example: masked vector addition and fused add + ReLU."""

import torch
import triton
import triton.language as tl
from triton.testing import do_bench


@triton.jit
def vector_add_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    APPLY_RELU: tl.constexpr,
):
    tile_start = tl.program_id(axis=0) * BLOCK_SIZE
    offsets = tile_start + tl.arange(0, BLOCK_SIZE)
    valid = offsets < n_elements

    a = tl.load(a_ptr + offsets, mask=valid, other=0.0)
    b = tl.load(b_ptr + offsets, mask=valid, other=0.0)
    result = a + b
    if APPLY_RELU:
        result = tl.maximum(result, 0.0, propagate_nan=tl.PropagateNan.ALL)
    tl.store(out_ptr + offsets, result, mask=valid)


def vector_add(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    relu: bool = False,
    block_size: int = 1024,
) -> torch.Tensor:
    """Add two contiguous FP32 CUDA vectors, optionally applying ReLU."""
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("a and b must be vectors of the same length")
    if not a.is_cuda or a.device != b.device:
        raise ValueError("a and b must be on the same CUDA device")
    if a.dtype != torch.float32 or b.dtype != torch.float32:
        raise ValueError("a and b must both use float32")
    if not a.is_contiguous() or not b.is_contiguous():
        raise ValueError("a and b must be contiguous")
    if block_size <= 0 or block_size & (block_size - 1):
        raise ValueError("block_size must be a positive power of two")

    out = torch.empty_like(a)
    n_elements = a.numel()
    if n_elements == 0:
        return out

    grid = (triton.cdiv(n_elements, block_size),)
    with torch.cuda.device(a.device):
        vector_add_kernel[grid](
            a, b, out, n_elements, BLOCK_SIZE=block_size, APPLY_RELU=relu
        )
    return out


def check_correctness() -> None:
    for size in (0, 1, 1000, 1024, 1025, 98_432):
        a = torch.randn(size, device="cuda", dtype=torch.float32)
        b = torch.randn_like(a)
        expected = a + b
        torch.testing.assert_close(vector_add(a, b), expected)
        torch.testing.assert_close(
            vector_add(a, b, relu=True), torch.relu(expected)
        )

    # A small, deterministic check that covers NaN propagation and clamping.
    a = torch.tensor([-3.0, 0.0, 5.0, float("nan")], device="cuda", dtype=torch.float32)
    b = torch.tensor([1.0, 0.0, 2.0, 0.0], device="cuda", dtype=torch.float32)
    torch.testing.assert_close(
        vector_add(a, b, relu=True), torch.relu(a + b), equal_nan=True
    )
    print("Vector add and fused add + ReLU passed the correctness checks.")


def benchmark() -> None:
    size = 1 << 24
    a = torch.randn(size, device="cuda", dtype=torch.float32)
    b = torch.randn_like(a)
    cases = (
        ("PyTorch add", lambda: a + b, 3),
        ("Triton add", lambda: vector_add(a, b), 3),
        ("PyTorch add + ReLU", lambda: torch.relu(a + b), 5),
        ("Triton fused add + ReLU", lambda: vector_add(a, b, relu=True), 3),
    )

    # Compile outside each timed measurement. do_bench handles GPU timing.
    for _, run, _ in cases:
        run()
    torch.cuda.synchronize()

    print(f"\n{size:,} FP32 elements on {torch.cuda.get_device_name()}")
    for label, run, transfers in cases:
        milliseconds = do_bench(run, return_mode="median")
        logical_bytes = size * a.element_size() * transfers
        bandwidth = logical_bytes / (milliseconds * 1e6)
        print(f"{label:24s} {milliseconds * 1000:9.2f} us  {bandwidth:8.1f} GB/s")


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("This example requires an NVIDIA GPU and CUDA-enabled PyTorch.")
    check_correctness()
    benchmark()
