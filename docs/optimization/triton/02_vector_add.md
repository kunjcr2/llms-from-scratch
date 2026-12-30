# Vector Addition — Triton Lecture 2

[Watch Mayank Pratap Singh's lecture](https://www.youtube.com/watch?v=UnxI9wjktu4). This follows [Lecture 1](01_gpu_programming_foundations.md) and applies its GPU execution and memory model to a first kernel. The companion [Python example](02_vector_add.py) includes vector addition, fused add + ReLU, correctness checks, and a benchmark against eager PyTorch.

## 0:00–8:13 — Plan the kernel

- **[0:00](https://www.youtube.com/watch?v=UnxI9wjktu4&t=0s)** — Given vectors `a` and `b`, produce `out[i] = a[i] + b[i]`. Each output is independent, so multiple GPU programs can compute different tiles of the result.
- **[1:14](https://www.youtube.com/watch?v=UnxI9wjktu4&t=74s)** — Ten elements with a tile size of four require three programs. The last program covers offsets 8–11, but only 8 and 9 are in bounds. Every program follows the same pattern: find its offsets, then load, add, and store.
- **[2:50](https://www.youtube.com/watch?v=UnxI9wjktu4&t=170s)** — The kernel runs on the GPU. The launcher runs in Python, allocates the output, chooses the grid, and passes the tensors and settings to the kernel.
- **[3:13](https://www.youtube.com/watch?v=UnxI9wjktu4&t=193s)** — `triton` provides compilation and launches. `triton.language`, conventionally imported as `tl`, provides operations such as `program_id`, `arange`, `load`, and `store`. The loads bring the operands into the execution pipeline via the memory hierarchy, and the store makes results available in the output tensor.
- **[4:41](https://www.youtube.com/watch?v=UnxI9wjktu4&t=281s)** — A decorator such as `@shout` is shorthand for reassigning the function as `greet = shout(greet)`. With **[5:44](https://www.youtube.com/watch?v=UnxI9wjktu4&t=344s)**'s `@triton.jit`, the function becomes a kernel that Triton specializes and compiles on demand, with reuse from the compilation cache.
- **[6:47](https://www.youtube.com/watch?v=UnxI9wjktu4&t=407s)** — Kernel bodies use Triton operations, arithmetic, and supported control flow. Put host-side Python objects and library calls, such as tensor allocation or NumPy routines, in the launcher.

## 8:13–26:14 — Find, mask, and process a tile

- **[8:13](https://www.youtube.com/watch?v=UnxI9wjktu4&t=493s)** — The launcher passes a tensor's device pointer. A pointer carries an element type, so `a_ptr + 5` means five elements past the starting address, or 20 bytes for FP32.
- **[9:26](https://www.youtube.com/watch?v=UnxI9wjktu4&t=566s)** — `n_elements` is the actual vector length. `BLOCK_SIZE` is the number of logical elements assigned to a program. One million elements with `BLOCK_SIZE=1024` require 977 programs. Small tiles can create too many tiny programs. Large tiles can raise register use, reduce concurrency, or cause spills.
- **[11:45](https://www.youtube.com/watch?v=UnxI9wjktu4&t=705s)** — Annotating `BLOCK_SIZE` with `tl.constexpr` makes the tile shape available at compile time. Changing that value can trigger a separate compilation. The range in this kernel, `tl.arange(0, BLOCK_SIZE)`, uses a power-of-two tile size. The input length can be any size.
- **[15:56](https://www.youtube.com/watch?v=UnxI9wjktu4&t=956s)** — `tl.program_id(0)` gives the program's coordinate on the launch grid. A 1D vector uses one axis. A matrix kernel can use two grid axes to identify its row and column tiles.
- **[17:35](https://www.youtube.com/watch?v=UnxI9wjktu4&t=1055s)** — Compute the first element as `pid * BLOCK_SIZE`. At **[20:13](https://www.youtube.com/watch?v=UnxI9wjktu4&t=1213s)**, add `tl.arange(0, BLOCK_SIZE)` to get the full offset vector. In the ten-element example, program 2 computes `8 + [0, 1, 2, 3]`.
- **[21:22](https://www.youtube.com/watch?v=UnxI9wjktu4&t=1282s)** — Compare the offsets with `n_elements` to get a Boolean mask. Program 2 gets `[True, True, False, False]`. Use the same mask for both input loads and the output store, so the final tile never touches addresses beyond the vector.
- **[22:50](https://www.youtube.com/watch?v=UnxI9wjktu4&t=1370s)** — `tl.load(a_ptr + offsets, mask=valid, other=0.0)` reads the valid addresses and substitutes zero for masked lanes in the companion code. Consecutive addresses let the GPU coalesce accesses into fewer transactions. **[23:36](https://www.youtube.com/watch?v=UnxI9wjktu4&t=1416s)** illustrates this with a contiguous run. Transaction granularity depends on the memory level and alignment.
- **[24:22](https://www.youtube.com/watch?v=UnxI9wjktu4&t=1462s)** — Load the second input using the same offsets. Add the two tiles elementwise. At **[25:42](https://www.youtube.com/watch?v=UnxI9wjktu4&t=1542s)**, store the sums using the original mask. For the final example tile, the valid results are `5 + 2 = 7` and `3 + 8 = 11`.

## 26:14–34:27 — Launch the grid

- **[26:14](https://www.youtube.com/watch?v=UnxI9wjktu4&t=1574s)** — Program instances execute the same code on disjoint output tiles. The GPU schedules them as resources become available.
- **[27:18](https://www.youtube.com/watch?v=UnxI9wjktu4&t=1638s)** — The launcher allocates the output with `torch.empty_like(a)` and uses `a.numel()` for the element count. The kernel writes every valid element, so zero-initializing the output would add unnecessary work.
- **[28:34](https://www.youtube.com/watch?v=UnxI9wjktu4&t=1714s)** — `triton.cdiv(n, block_size)` rounds up to cover the tail. `(3,)` is a one-dimensional grid of three programs. At **[29:37](https://www.youtube.com/watch?v=UnxI9wjktu4&t=1777s)**, the lecture computes the grid with `lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)` so the launch follows the tile size supplied to the kernel.
- **[30:55](https://www.youtube.com/watch?v=UnxI9wjktu4&t=1855s)** — Call the decorated kernel as `add_kernel[grid](...)`. After any compilation and launch setup, Python can continue while the GPU computes on its stream. Use GPU-aware timing when measuring execution.
- **[32:08](https://www.youtube.com/watch?v=UnxI9wjktu4&t=1928s)** — The first call for an uncached specialization includes compilation. On NVIDIA, Triton lowers through intermediate representations to PTX and machine code. Warm up each configuration before benchmarking steady-state execution.
- **[33:04](https://www.youtube.com/watch?v=UnxI9wjktu4&t=1984s)** — In a 4-warp NVIDIA launch, 128 threads share the work of a 1,024-element tile. That is eight elements per thread in an even mapping. The compiler chooses the actual layout, so `BLOCK_SIZE` and the thread count are separate settings.

## 34:27–42:20 — Verify and benchmark

- **[34:27](https://www.youtube.com/watch?v=UnxI9wjktu4&t=2067s)** — Compare against eager PyTorch before timing. The lecture uses 98,432 elements with a tile size of 1,024, leaving 128 valid positions in the final tile. It reports `allclose=True` and zero maximum absolute error for that run.
- **[35:50](https://www.youtube.com/watch?v=UnxI9wjktu4&t=2150s)** — Test sizes 1, 1,000, 1,024, and 1,025. These cover a mostly masked tile, a partial tile, a full tile, and a second tile with one real element. The companion script checks both kernels and also covers an empty vector.
- **[36:55](https://www.youtube.com/watch?v=UnxI9wjktu4&t=2215s)** — A host stopwatch around an asynchronous launch mainly measures enqueue time. Use `triton.testing.do_bench` to warm up and time GPU work. At **[37:26](https://www.youtube.com/watch?v=UnxI9wjktu4&t=2246s)**, convert milliseconds to effective bandwidth: `GB/s = bytes / (ms * 1e6)`. FP32 vector add counts 12 logical bytes per element, two reads and one write.
- **[37:54](https://www.youtube.com/watch?v=UnxI9wjktu4&t=2274s)** — On the lecture's H100, large vectors bring Triton and eager PyTorch to roughly 3,000 GB/s. The reported peak for the Triton run is about 91% of the 3,350 GB/s HBM specification. For small vectors, launch overhead weighs more heavily. The throughput calculation uses logical tensor traffic, so it is an estimate rather than a hardware memory counter.
- **[39:25](https://www.youtube.com/watch?v=UnxI9wjktu4&t=2365s)** — Vector add does one FLOP for 12 bytes, about 0.083 FLOP/byte. This is far below the lecture's FP32 roofline ridge of about 20 FLOP/byte, making large streaming additions bandwidth-bound.
- **[40:34](https://www.youtube.com/watch?v=UnxI9wjktu4&t=2434s)** — In the lecture's $2^{26}$-element sweep, 128-element tiles lagged, while tiles from 256 through 4,096 gave broadly similar bandwidth. At **[41:19](https://www.youtube.com/watch?v=UnxI9wjktu4&t=2479s)**, matrix multiplication illustrates why tile size can matter more when multiple outputs reuse the same loaded operands.

## 42:20–46:12 — Fuse add and ReLU

- **[42:20](https://www.youtube.com/watch?v=UnxI9wjktu4&t=2540s)** — Eager `torch.relu(a + b)` writes the sum to a temporary tensor, then a second kernel reads it to apply ReLU. A fused kernel applies `tl.maximum(sum, 0.0)` to the tile before the final store. This removes one write and one read of the intermediate.
- **[45:15](https://www.youtube.com/watch?v=UnxI9wjktu4&t=2715s)** — For FP32, the simplified byte count drops from 20 to 12 per element, a 40% reduction. The bandwidth-only ratio is about 1.67×. The lecture reports **449 μs** for eager PyTorch and **271 μs** for fused Triton on its H100, or about **1.66×**. Actual timings depend on the device, input size, and whether the baseline already fuses the operators.

## 46:12–52:23 — Common mistakes and debugging

- **[46:12](https://www.youtube.com/watch?v=UnxI9wjktu4&t=2772s)** — A missing mask may appear harmless on a multiple of the block size. Run a tail case to catch out-of-bounds loads or stores. GPU errors can surface at a later synchronization point because launches are asynchronous.
- **[47:11](https://www.youtube.com/watch?v=UnxI9wjktu4&t=2831s)** — Check that the inputs are CUDA tensors on the same device. Move CPU inputs to the intended GPU before calling this launcher.
- **[48:14](https://www.youtube.com/watch?v=UnxI9wjktu4&t=2894s)** — A slice such as `a[::2]` has stride two. Pointer-plus-offset arithmetic assumes stride one, so a noncontiguous view needs an explicit contiguous copy or a stride-aware kernel. The companion launcher validates contiguity so the copy cost stays visible to the caller.
- **[49:48](https://www.youtube.com/watch?v=UnxI9wjktu4&t=2988s)** — A tile size of 1,000 fails the power-of-two range requirement in this example. `tl.device_print` can inspect running GPU programs, and their output can arrive in any order. `TRITON_INTERPRET=1` runs kernel instances sequentially for inspecting offsets and masks with Python tools. [Triton debugging guide](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html)
- **[51:18](https://www.youtube.com/watch?v=UnxI9wjktu4&t=3078s)** — The complete pattern is program ID → tile offsets → bounds mask → masked loads → elementwise math → masked store. At **[52:23](https://www.youtube.com/watch?v=UnxI9wjktu4&t=3143s)**, the lecture previews row-wise reductions for softmax.

## Run the example

On a machine with CUDA-enabled PyTorch, Triton, and an NVIDIA GPU, run:

```bash
python docs/optimization/triton/02_vector_add.py
```

The script checks outputs against eager PyTorch before timing four paths: eager add, Triton add, eager add + ReLU, and fused Triton add + ReLU. [Official Triton vector-add tutorial](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)

The [standalone ReLU example](02_relu.py) isolates the activation from the fused kernel. It checks negative, zero, positive, and NaN inputs against PyTorch and exercises empty, full, and partial tiles.

```bash
python docs/optimization/triton/02_relu.py
```
