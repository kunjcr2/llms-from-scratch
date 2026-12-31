# 6. GPU Architecture and Triton Kernels

This lecture connects the GPU programming model to the hardware that determines kernel performance. The central idea is to map work into cooperating thread blocks, reuse data in fast on-chip storage, and measure the resulting implementation rather than relying only on a high-level operation count.

## 1. GPU memory and execution model

An NVIDIA GPU contains roughly hundreds of **streaming multiprocessors** (SMs). Each SM has registers and an on-chip L1/shared-memory resource; the whole chip shares a larger L2 cache and high-bandwidth memory (HBM). The important hierarchy is:

- **Registers:** private to a thread; smallest and fastest storage.
- **Shared memory / L1:** per-SM on-chip storage. Software can explicitly manage the shared-memory view, whereas the cache is managed by hardware.
- **L2 cache:** shared across the GPU.
- **HBM:** large global memory, but the farthest and slowest level in this hierarchy.

Capacity generally increases as storage becomes farther from the SM, while bandwidth and access speed decrease. A kernel should therefore avoid repeatedly transferring values from HBM when it can reuse them in registers or shared memory.

GPU code is launched as a **grid** of **thread blocks** (also called CTAs), each containing individual **threads**. A block is scheduled on an SM. Threads in the same block can cooperate through the SM's shared memory; separate blocks cannot use a shared-memory region together. This distinction is unimportant for independent elementwise work, but essential for reductions, softmax, and matrix multiplication:

```text
block: load a working set from HBM -> cooperate / reuse local data -> write result to HBM
grid:  many independent blocks performing this pattern in parallel
```

Recent architectures add features such as thread-block clusters and tensor memory, but the lecture uses the thread/block/grid model as the foundation.

## 2. Warps, latency hiding, and occupancy

The hardware groups the threads of a block into **warps** of 32 threads. Threads in one warp execute the same instruction in lockstep. If a branch sends some lanes through one path and some through another, the warp must execute both paths serially with the irrelevant lanes inactive. This **control divergence** wastes execution capacity, so neighboring threads should ideally follow the same control flow.

An SM keeps multiple warps resident. When a warp stalls on a long HBM load, the warp scheduler can immediately run another ready warp. This inexpensive switching hides memory latency; it is a major reason a GPU can sustain high throughput despite slow global-memory accesses.

**Warp occupancy** is the fraction of the hardware's maximum resident warps that can be active. Register pressure is one constraint:

- A thread can use at most 255 registers.
- An SM has a fixed register file, so using more registers per thread allows fewer concurrently resident threads and blocks.
- Higher occupancy is useful for latency hiding, but it is not automatically better. A lower-occupancy kernel may still win if each thread does more useful work or reduces other overheads.

For the lecture's B200-style example, a block of 128 threads using 160 registers per thread consumes about `128 * 160 = 20,480` registers. With about 65,000 registers available per SM, at most three such blocks fit. Three 128-thread blocks are 12 warps; against a 64-warp maximum, occupancy is about `12 / 64 = 18.75%`. This quantifies a tradeoff, not a verdict that the kernel must be changed.

**Thread coarsening** illustrates the tradeoff: instead of assigning one element to each thread, assign several elements to each thread. This reduces thread count and scheduling overhead, while increasing the work and often the registers used by each thread.

## 3. Two distinct memory-access hazards

### Shared-memory bank conflicts

Shared memory is divided into 32 banks, each four bytes wide in the lecture's model. In a given cycle, each bank can serve at most one distinct thread access. If several threads in a warp access addresses that map to the same bank, those accesses serialize: a **bank conflict**.

For example, 32 threads accessing a column of an unfavorably laid-out shared-memory matrix can produce a 32-way conflict. Row access may avoid it, but matrix multiplication and transposes require both row- and column-like traversals, so layout cannot always be chosen to avoid conflicts directly. Techniques such as **swizzling** rearrange the shared-memory layout to spread a problematic access pattern across banks.

### Global-memory coalescing

When a warp accesses HBM, the hardware combines nearby requests into cache-line-sized transactions (128 bytes in the lecture's example). Access is **fully coalesced** when neighboring threads load adjacent values from the same cache line. For a row-major matrix, assigning adjacent columns to adjacent threads is naturally coalesced; sending those threads down a column can fetch many cache lines whose other values are unused.

Bank conflicts and coalescing both depend on access layout, but they apply to different memories: bank conflicts concern on-chip shared memory, while coalescing concerns global HBM traffic.

## 4. Blocks arrive in waves

The logical grid may contain any number of blocks, but the GPU has a finite number of SMs. Blocks therefore execute in waves. If a GPU has 148 usable SM slots and a launch has 160 blocks, 148 can execute first and the remaining 12 form a small final wave. Most SMs are idle during that tail.

This is another form of occupancy loss, distinct from warp occupancy inside an SM. Changing a tile or block shape can change the block count and reduce a poor final wave, though one cannot simply split a cooperating block across SMs.

## 5. Benchmark before optimizing; profile to explain

Use an iterative workflow:

1. Benchmark the end-to-end kernel or operation.
2. Profile it to identify what actually runs and where time is spent.
3. Change one relevant part of the implementation.
4. Benchmark and profile again.

Benchmarking gives a runtime summary and reveals scaling with tensor shape; profiling identifies the CUDA kernels and bottlenecks behind that time. GPU timing needs special care:

- Warm up first, so lazy compilation and one-time initialization are excluded.
- Run multiple trials; inspect a distribution or a tail statistic when variance matters.
- Use CUDA timing events and synchronize before reading the elapsed time, because GPU execution is asynchronous with respect to the CPU.

Small matrix multiplies can take nearly constant time over a range of dimensions because they fail to use the hardware fully. A profiler also reveals that an apparently single PyTorch expression can select different implementation kernels for different tensor shapes. Kernel names may encode the library, target architecture, datatype, and tile shape; for example, a `64 x 64 x 16` tile describes a different implementation choice from `32 x 32 x 16`.

## 6. GeLU: kernel fusion makes an elementwise operation fast

GeLU is elementwise, but a direct PyTorch transcription of its tanh-based approximation can create one kernel per primitive operation. Each kernel writes an intermediate to HBM, and the next one reads it back. The arithmetic itself is small; repeated global-memory traffic and launches make the composition slow.

The library GeLU implementation uses one CUDA kernel. `torch.compile` can also examine the computation graph and fuse the expression into a single Triton-generated kernel. The fused form reads each input element once, computes the expression locally, and writes the output once. A hand-tuned library kernel may still outperform a generated kernel, so correctness-preserving fusion does not eliminate the need for measurement.

## 7. Triton’s block-oriented model

CUDA naturally asks, “what does this individual thread do?” This offers detailed control, but operations that require cooperation also require explicit synchronization and shared-memory bookkeeping.

Triton instead asks, “what does this program instance / block do?” The conceptual form is:

1. Identify the block’s portion of the tensor.
2. Construct its offsets and pointers.
3. Load a tile from HBM.
4. Compute on the locally available values.
5. Store the result back to HBM.

For an elementwise kernel over `n` elements with block size `B`, program instance `p` covers offsets

```text
offsets = p * B + arange(0, B)
```

It loads `x_ptr + offsets`, computes a vector of outputs, and stores to `y_ptr + offsets`. A mask `offsets < n` handles the partial final block safely; masked lanes neither read nor write outside the tensor. This makes the code resemble vectorized tensor code while the compiler determines the detailed mapping to threads, registers, and shared memory.

Triton source is a specification, not code executed directly by a Python-like Triton runtime on the GPU. The compiler lowers it to PTX, NVIDIA's GPU assembly intermediate representation, and then to code for the target hardware. PTX exposes per-thread operations such as global loads, register arithmetic, and global stores. One compiled program is run by many threads; block and thread IDs distinguish their data. Compilers may also coarsen the work, for example by making one thread handle eight elements.

Hardware placement decisions remain partly hidden. A load may stall its warp, but the SM can execute another resident warp while the HBM request completes. The compiler chooses much of the register/shared-memory placement, while the hardware controls scheduling across SMs and warps.

## 8. Row-wise softmax and reductions

For an `M x N` input, stable row-wise softmax is

```text
m_i = max_j x[i, j]
y[i, j] = exp(x[i, j] - m_i) / sum_j exp(x[i, j] - m_i)
```

A naive PyTorch implementation expresses maximum, subtraction, exponential, sum, and division as separate operations. Without fusion, those operations create several kernel launches and repeated HBM reads and writes. The lecture counts five `M*N` reads and three `M*N` writes for that version.

When one row fits in a block, assign one block to each row. Load the row, using `-infinity` for masked positions so they contribute zero probability; compute its maximum, exponentials, normalizer, and outputs locally; then store the normalized row. Rows are independent, so no communication between blocks is required. Tensor strides map a multidimensional index to its address; changing the pointer arithmetic can support a column-wise traversal, though its access pattern may have different performance properties.

When a row is wider than a block, a block still owns the whole row, but processes it in successive **tiles**. Each thread repeatedly loads its position in each tile and adds it to a local accumulator. After all tiles have been visited, reduce the per-thread accumulators and write the one row result. This is different from splitting the row among independent blocks: these tiles belong to one block because the final reduction needs their joint result. Triton lets the compiler decide whether the accumulator resides in registers or, when it is too large, shared memory.

## 9. Tiled matrix multiplication and fusion

For `A` of shape `M x K` and `B` of shape `K x N`, the output is `C = A B` with shape `M x N`.

A valid naive kernel assigns one output element `C[i, j]` to each work item and loops over `k`. It performs on the order of `M*K*N` HBM reads, because values of `A` and `B` are fetched again for neighboring output elements. Since the arithmetic is also order `M*K*N`, its arithmetic intensity is only constant order.

An ideal but usually impossible alternative loads all of `A` and `B` into shared memory, reads each input value once, and reuses it for the full product. That reduces reads to quadratic order and can yield arithmetic intensity of order `N` for square matrices, but real inputs do not fit in shared memory.

**Tiling** is the practical middle ground:

- Partition `C` into output tiles; assign one output tile to a thread block.
- For that tile, repeatedly load the corresponding `A` row tile and `B` column tile for each segment of the `K` dimension.
- Multiply these local tiles and accumulate their partial product locally.
- After the `K` sweep, write the completed output tile to HBM once.

Globally this still traverses the matrix product, but locally it behaves like the ideal shared-memory implementation. Arithmetic intensity rises to the order of the tile size: larger tiles offer more reuse, but are bounded by fast-memory capacity and can worsen occupancy. Correct pointer arithmetic must incorporate the tensor strides because multidimensional tensors are stored linearly.

If the following operation is elementwise, such as a ReLU after the matrix product, apply it to the accumulator before the final store. This **kernel fusion** avoids writing the unfused matmul result to HBM only to read it immediately for the activation.

## 10. Takeaways

- The clean thread/block/grid abstraction is necessary for correctness, but warps, registers, bank conflicts, coalescing, and scheduling waves determine real performance.
- Think in blocks: load a reusable working set, compute cooperatively, and minimize HBM traffic.
- Coalesced global loads and conflict-free shared-memory layouts address different bottlenecks.
- Tiling turns otherwise redundant HBM accesses into local reuse; it is the core strategy behind efficient reductions and matrix multiplication.
- Benchmarking establishes whether a change helps; profiling explains why and reveals the kernels actually selected or generated.
