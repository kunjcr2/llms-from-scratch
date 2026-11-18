# 5. Introduction to Systems

This lecture introduces the hardware and programming ideas needed to make language-model workloads run efficiently. The central shift is from asking only how many operations a model performs to asking how those operations map onto parallel hardware and move data through its memory hierarchy. Modern accelerators can perform arithmetic much faster than they can fetch data, so performance often depends on reusing data, reducing transfers, and keeping specialized matrix units busy.

## 1. Why systems matter for language models

Compute has been a major resource behind improvements in language models. Since increasing CPU clock speed stopped being the main path to more performance, hardware has scaled largely by doing more work in parallel. GPUs provide many compute units, and specialized matrix-multiply hardware has made dense linear algebra especially fast. More devices and better parallelization can add still more compute, provided memory and communication can keep up.

The lecture’s motivating puzzle is that matrix-multiplication throughput does not rise smoothly with matrix dimension. Larger matrices generally give the hardware more work and improve utilization, but particular sizes can perform much worse than nearby sizes. The causes include memory alignment, tile boundaries, and how many waves of work fit across the GPU’s streaming multiprocessors (SMs).

Understanding this behavior is useful beyond kernel writing. Architecture choices, model shapes, and hardware utilization all depend on knowing what the accelerator can execute efficiently. A systems-aware model designer can distinguish a theoretical FLOP count from the work the machine can actually sustain.

## 2. GPU hardware mental model

### CPU and GPU design goals

A CPU is designed for low latency on a small number of complex, sequential tasks. It has substantial control logic for branching and relatively few arithmetic units. A GPU is designed for throughput: it has many lightweight compute units and can keep working on other tasks while some work is waiting.

This makes GPUs a good fit for workloads such as matrix multiplication, where many similar operations can be carried out in parallel. A GPU is less naturally suited to irregular control flow in which neighboring work items need to do very different things.

### Streaming multiprocessors and execution units

The GPU’s basic compute building block is the streaming multiprocessor. An SM has ordinary arithmetic units, specialized matrix-multiply units (called Tensor Cores on NVIDIA GPUs), scheduling hardware, and fast local storage such as registers and shared memory. A GPU contains many SMs, which can independently work on different portions of a problem.

The matrix-multiply units are especially important. Since the V100 generation, GPUs have included dedicated Tensor Cores that perform matrix products at much higher throughput than general-purpose arithmetic units. This creates a large gap between the throughput of matrix multiplication and other floating-point operations. As a result, scalable machine-learning workloads are often designed to express as much work as possible as matrix multiplies.

### Memory hierarchy

Accelerators have several levels of storage with different capacities and access costs:

- **Registers** are very small and fast, private to a thread.
- **Shared memory** is on-chip storage that threads in a block can use together. Programmers can manage it directly to share and reuse data.
- **Caches** can retain nearby or recently used data, but unlike shared memory, the programmer generally does not directly control their contents.
- **Global memory (HBM/DRAM)** is much larger, but farther from the compute units and more expensive to access.
- **Host memory** is CPU memory and can extend capacity, but moving data between host and device is slower still.

The practical rule is to avoid repeatedly fetching the same values from global memory when they can be reused from registers or shared memory. SRAM is fast and physically close to compute, but expensive in area and energy; DRAM provides capacity more economically. This is why accelerators combine multiple memory types rather than making the whole device from SRAM.

### GPU programming vocabulary

- A **thread** is a lightweight work item. GPU threads follow the SIMT model: threads in a group execute the same instruction on different data.
- A **warp** is the scheduling and execution group of 32 threads. The hardware schedules warps, which reduces per-thread scheduling overhead.
- A **block** is a group of threads assigned to one SM. Threads in a block can cooperate through that SM’s shared memory.

These units determine how work and data can be organized. For instance, shared-memory cooperation is available within a block, while separate blocks are independent and may run on different SMs.

## 3. TPUs and common accelerator ideas

TPUs and GPUs have different proportions of compute and control hardware, but share a similar high-level structure: fast matrix-multiply hardware, parallel vector operations, and a hierarchy of local fast memory and larger high-bandwidth memory. The GPU’s Tensor Core (a matrix arithmetic unit) corresponds to the TPU’s matrix-multiply unit (MXU); both use systolic-array designs to stream operands through multiply-accumulate hardware.

A typical GPU has many relatively small matrix units, offering flexibility across workloads. A TPU has fewer, larger matrix units and is more specialized for large matrix operations. Consequently, small matrix dimensions or batch sizes may underutilize a TPU’s large units. The vocabulary can be confusing: TPU documentation may call a whole processor a “TensorCore,” while GPU usage often means the matrix-multiply unit inside an SM.

The useful transferable ideas are the memory hierarchy, data reuse, and mapping matrix work onto specialized units. Differences in interconnect and multi-chip networking also matter, especially when scaling beyond a single accelerator.

## 4. The compute–memory gap and roofline model

Compute throughput has grown faster than memory bandwidth and inter-device communication. This widening gap means that more workloads are limited by data movement instead of arithmetic. To reason about the limit, use the roofline model:

- In the **memory-bound** region, throughput is limited by how quickly operands can be moved. Doing more arithmetic per byte transferred can improve performance.
- In the **compute-bound** region, the arithmetic units are saturated. More work of the same kind does not improve throughput beyond the hardware’s compute ceiling.

Operational intensity is the amount of computation performed per byte moved. A kernel with low operational intensity tends to be memory-bound; one with enough reuse can reach the compute ceiling. Many of the optimizations in this lecture raise operational intensity or reduce bytes transferred.

## 5. Six techniques for efficient GPU workloads

### 5.1 Reduce control-flow divergence

Threads in a warp execute the same instruction stream. When a condition sends some threads down one branch and others down another, the warp generally executes each branch with inactive threads masked off. The branches are serialized within that warp, wasting lanes during each branch. This is called **control divergence**.

For simple elementwise choices, a masked operation (for example, selecting or multiplying by a mask) may use the lanes more efficiently than divergent control flow. Branching is not always avoidable, but branch behavior across neighboring threads should be considered when designing kernels.

### 5.2 Use lower precision where the computation permits

Reducing the number of bits per value cuts memory traffic and can enable much higher matrix-multiply throughput. Common formats include FP32, BF16, FP8 variants such as E4M3 and E5M2, and newer block-scaled formats. Lower precision is not a uniform switch: matrix products may use low-precision inputs while accumulating partial sums at higher precision, and operations such as softmax or exponentiation may need more precision for numerical stability.

FP8 has limited exponent range, so scaling is needed to represent values safely. Block-scaled formats use multiple scale factors for different groups of values, adapting to variation in magnitude within a tensor. This complexity creates layout issues: a transpose may change which values share a scale factor, so implementations may retain both a quantized matrix and a separately quantized transpose. Quantization also adds overhead, so lower bit width does not guarantee a proportional end-to-end speedup. The appropriate format and layers to quantize are empirical and depend on training stability and model quality.

### 5.3 Trade computation for memory with recomputation

When memory is the scarce resource, it can be faster or more feasible to discard intermediate values and recompute them later. This reduces the amount of activation data that must be stored, at the cost of extra arithmetic. Checkpointing and the backward pass of FlashAttention use this tradeoff.

### 5.4 Fuse operators

A sequence of separate operations may write an intermediate result to global memory and then read it back for the next operation. **Fusion** combines operations so intermediate values can remain in registers or shared memory. This reduces kernel launches and, more importantly, avoids some global-memory traffic. Fusion is most useful when it removes materialized intermediates; it can be constrained by register use and the amount of work that fits in a kernel.

### 5.5 Coalesce memory accesses

Memory systems transfer data in aligned chunks or bursts. A warp’s accesses are **coalesced** when neighboring threads request nearby addresses that can be served by a small number of such transfers. Poorly ordered accesses can make the hardware fetch many chunks even when each thread needs only one value.

For a row-major matrix, adjacent columns are contiguous. Assigning neighboring threads to neighboring columns therefore tends to coalesce loads; having them traverse a column can scatter the accesses across many memory regions. Data layout, indexing, row width, and alignment all influence how many bytes are transferred for a tile.

### 5.6 Tile work to reuse data in fast memory

**Tiling** partitions a computation into smaller blocks that can fit in shared memory. For matrix multiplication, a block loads tiles from the two input matrices, computes partial products and accumulates an output tile while reusing those inputs, then writes the result back to global memory.

In a naive `N x N` matrix multiplication, an input value may be fetched repeatedly from global memory. With a tile width `T`, each input can be reused across about `T` operations while it is resident in shared memory, reducing global-memory reads by roughly a factor of `T` in the idealized analysis. This reuse is why tiling is central to fast matrix multiplication and can also benefit other operations with local data reuse.

Tile sizes are a tradeoff. Larger tiles increase reuse but consume more shared memory and can reduce the number of blocks that fit on an SM. Irregular dimensions create partially empty edge tiles, and misaligned boundaries can force extra memory transactions. Libraries and compilers often choose tile shapes automatically; autotuning benchmarks candidate configurations for a particular shape and device.

## 6. Why matrix throughput has irregular patterns

The motivating throughput plot can be understood as the interaction of several effects:

1. **Utilization and roofline:** small matrices may not provide enough work to fill the compute units. Throughput rises as the workload becomes large enough to use them.
2. **Alignment and coalescing:** dimensions that align well with memory burst widths let threads fetch useful contiguous data efficiently. Padding can sometimes improve speed by aligning rows or tiles, even though it adds nominal work.
3. **Tile divisibility:** a dimension that is just over a tile boundary can introduce skinny edge tiles with little useful work. The best shape depends on tile sizes, shared-memory capacity, and access alignment.
4. **Wave quantization:** blocks are scheduled across a fixed number of SMs in waves. In the lecture’s A100 example, a `256 x 128` tile configuration needs 98 blocks at dimension 1792, which fits within 108 SMs. Increasing the dimension to 1793 raises the block count to 120, requiring a second wave for the remaining blocks. Much of the GPU can be idle during this final partial wave, causing a sharp throughput drop.

These effects explain why performance can change abruptly when a dimension changes by one. The number of mathematical operations alone does not predict runtime; the shape’s fit to the hardware’s memory transfers, tiles, and scheduling waves matters too.

## 7. FlashAttention as a systems case study

Standard attention computes scores from queries and keys, normalizes them with softmax, then combines the probabilities with values:

```text
S = Q K^T
P = softmax(S)
O = P V
```

A naive implementation materializes the sequence-length-by-sequence-length score and probability matrices in global memory. These intermediates require quadratic storage and substantial data movement, even though they are not needed after the output is computed.

FlashAttention combines tiling, fusion, and recomputation to reduce that traffic. It loads query, key, and value tiles into fast on-chip memory, computes score tiles, and fuses the softmax and value-weighted sum as far as possible without writing the full `S` or `P` matrices to global memory. It is an exact attention algorithm (up to floating-point rounding), but it does not remove the quadratic arithmetic dependence on sequence length. Its main gains come from memory efficiency and the ability to handle longer sequences within a memory budget.

### Online softmax across tiles

Softmax appears to prevent tiling because each row’s normalization depends on all its scores. The solution is to maintain compact running statistics as score tiles arrive. For one query row, initialize `m = -infinity`, `l = 0`, and `a = 0`. Here `m` is the running maximum, `l` is the sum of exponentials relative to that maximum, and `a` is the correspondingly weighted value sum. For a new score block `x` and its value vectors `v`, compute:

```text
m_new = max(m, max(x))
l_new = exp(m - m_new) * l + sum(exp(x - m_new))
a_new = exp(m - m_new) * a + sum(exp(x - m_new) * v)
```

After all blocks, the attention output for that row is `a / l`. When a new block contains a larger maximum, the factor `exp(m - m_new)` rescales the previous accumulators so the result remains equivalent to a stable softmax over all scores. Only the running maximum, normalizer, and weighted output need to be carried forward; the full score matrix need not be stored.

During backpropagation, FlashAttention can recompute score tiles instead of saving the quadratic-size attention matrix. That spends additional arithmetic to save substantial memory. Together, tiling, fusion, online normalization, and recomputation let attention use the GPU memory hierarchy effectively.

## 8. Takeaways

- GPU performance depends on both the arithmetic and the path data takes through the memory hierarchy.
- Matrix multiplication receives exceptional hardware support, making it a central operation in machine learning systems.
- Improve throughput by keeping work parallel, using appropriate precision, fusing operations, coalescing accesses, and reusing data in tiles.
- Kernel performance can change sharply with shape because of alignment, partial tiles, and scheduling waves across SMs.
- FlashAttention illustrates how understanding hardware and algebra together can preserve the mathematical result while greatly reducing memory traffic.

