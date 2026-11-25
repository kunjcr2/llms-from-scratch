# 7. Overview of Parallelism

This lecture introduces the communication building blocks and model partitioning strategies used to train across multiple GPUs. The unifying concern is data movement: accelerator arithmetic is useful only when parameters, activations, and gradients reach the right compute units without communication becoming the bottleneck.

## 1. Why use multiple GPUs?

There are two main reasons to distribute training:

- **Capacity:** parameters, activations, gradients, and optimizer state may not fit in one GPU's high-bandwidth memory (HBM).
- **Throughput:** even if the model fits, more GPUs can process more data or divide model computation to finish sooner.

The second reason has a cost. Splitting work across GPUs introduces communication, so a parallel design must balance added compute against data-transfer time. The same basic principle applies within a GPU and across GPUs: computation is separated from some of the data it needs, and the system must move that data efficiently.

A useful hierarchy is:

1. Registers and shared memory close to an SM.
2. HBM within one GPU.
3. A link such as NVLink between GPUs in one node.
4. A network such as InfiniBand or Ethernet between nodes.

Each step outward generally increases communication cost. Replication can reduce communication at the expense of memory; sharding saves memory but requires data to move when needed.

## 2. Collective communication primitives

A **rank** is a participating process or device; in the lecture's examples, one rank corresponds to one GPU. **World size** is the number of ranks. A collective specifies a communication pattern across the participating ranks, allowing a communication library to choose how to implement it on the actual topology.

For four ranks, the core operations are:

| Operation | Result | Typical role in the lecture |
| --- | --- | --- |
| **Broadcast** | One rank's tensor is copied to every rank. | Distribute shared initialization or checkpoint data. |
| **Scatter** | A tensor on one rank is split into pieces and one piece is sent to each rank. | Distribute shards. |
| **Gather** | Pieces from all ranks are concatenated on one destination rank. | Collect distributed pieces centrally. |
| **Reduce** | Corresponding values across ranks are combined (for example, summed) and placed on one destination. | Combine values when only one rank needs the result. |
| **All-gather** | Pieces from all ranks are concatenated, and the full result is made available on every rank. | Reconstruct sharded parameters or activations. |
| **Reduce-scatter** | Corresponding values are reduced, then the reduced tensor is split across ranks. | Aggregate gradients while retaining only a shard on each rank. |
| **All-reduce** | Corresponding values are reduced and the complete reduced result is made available on every rank. | Synchronize replicated model gradients. |
| **All-to-all** | Each rank sends different pieces to specified destination ranks. | Route activations to experts in mixture-of-experts (MoE) models. |

The name **all** means each rank receives the resulting data. Reduce operations generally use an associative, commutative operation such as sum, max, or min. Scatter distributes; gather collects. Gather is concatenation, while reduce combines matching values.

All-reduce can be understood as reduce-scatter followed by all-gather: first compute each part of the reduced result and distribute those parts, then replicate the complete result. This decomposition becomes useful when the training design needs to keep only shards between communication steps.

For balanced all-to-all communication, imagine each rank's outgoing chunks as a matrix whose columns are destination ranks. Each destination receives its column from every source; this resembles a matrix transpose. MoE routing can be unbalanced because the input data determines which experts receive tokens, so load balance affects communication efficiency.

## 3. Hardware and communication software

GPUs in one node may communicate over PCIe or a higher-bandwidth interconnect such as NVLink, often connected through an NVSwitch. Multiple nodes are connected through a network such as InfiniBand or Ethernet. These links differ substantially in bandwidth and latency, so the topology shapes which parallelism strategies are practical.

**RDMA** (Remote Direct Memory Access) describes the ability to read or write remote memory without routing the data through the CPU's ordinary copying path. NVLink-based systems and InfiniBand can support GPU communication paths that avoid CPU mediation; standard Ethernet may require the CPU path, while RoCE (RDMA over Converged Ethernet) brings RDMA to Ethernet deployments. RDMA describes a communication capability; NVLink, InfiniBand, and Ethernet describe interconnect technologies.

**NCCL** implements collective communication for NVIDIA GPUs. Given an operation such as all-reduce, it accounts for the available topology and launches the communication work. PyTorch's `torch.distributed` provides a higher-level interface; NCCL is commonly used for GPU communication, while Gloo can be used for CPU-based distributed examples. The lecture uses these low-level collectives directly so the data movement remains visible.

## 4. Distributed programming model

A distributed program usually launches one process per rank. Each process knows its rank and the world size, initializes a process group, selects a device, and participates in collective calls. A master address and port coordinate process-group setup; they are not the high-throughput path used to move tensor payloads.

Processes execute asynchronously, so print order is not a reliable indication of rank order or completion order. A **barrier** waits until all ranks have reached that point. Barriers are useful for coordination and controlled measurements, but unnecessary barriers can make otherwise independent work wait.

GPU operations are also asynchronous with respect to the CPU. A correct timing measurement must account for both levels of asynchrony: wait for GPU work to finish and ensure ranks are aligned at the measurement boundary. An asynchronous collective can return control so independent computation can proceed; the program must wait on its completion before using the collective's output.

Collective calls must be made consistently by the participating ranks. Tensor shapes and dtypes must satisfy the operation's requirements. In the lecture's all-reduce example, the operation updates each rank's tensor in place; reduce-scatter and all-gather examples use separate input and output tensors.

## 5. Measuring communication

Communication benchmarks should warm up first, synchronize outstanding device work, align ranks before timing, run the collective, and synchronize again before recording elapsed time. This excludes launch and initialization effects and avoids stopping the timer while work is still running.

Effective bandwidth is estimated as bytes transferred divided by elapsed time. For an all-reduce of a payload with `S` bytes across `W` ranks, the lecture's ring-style accounting estimates traffic as approximately `2 * (W - 1) * S` across all ranks. If elapsed time is `t`, aggregate effective bandwidth is:

```text
effective bandwidth ~= 2 * (W - 1) * S / (W * t)
```

The exact traffic depends on the collective algorithm and topology; this estimate is a way to interpret a benchmark, not a replacement for knowing what the measured bandwidth counts. Reduce-scatter and all-gather each move roughly half the all-reduce traffic under this accounting, so their measured durations can be about half while their effective bandwidths are similar. Report measurement conditions and use repeated trials, since communication times vary.

## 6. Data parallelism (DDP)

In **data parallelism**, each rank holds a complete copy of the model and optimizer state, while the batch is divided across ranks. For example, a batch of 128 examples split over four ranks gives each rank 32 examples. Each rank performs a normal forward and backward pass on its local data.

The local losses and gradients differ because the data differs. After backpropagation, each rank all-reduces its parameter gradients and averages them. The resulting gradients are identical on all ranks, so every optimizer applies the same update and the model replicas remain synchronized.

Conceptually, this is standard training with a synchronization step after backward. It is modular because it does not require changing how the model's forward computation is partitioned. The same idea applies to a Transformer as to the lecture's MLP example.

DDP improves throughput when each rank has useful local work, but it keeps a full model copy on every GPU. It therefore does not solve the problem of model state exceeding one GPU's memory. The local batch must be large enough to divide across ranks; an evenly divisible batch is simplest. If dimensions do not divide evenly, implementations need an explicit policy such as padding or uneven partition handling.

## 7. Tensor parallelism

In **tensor parallelism**, ranks hold different pieces of each layer's parameters and cooperate to compute that layer. The lecture illustrates **column parallelism**: split a weight matrix by columns so each rank computes part of the layer's output dimensions.

For input `X` and a weight matrix divided into column shards, each rank computes its local output shard. If the following activation is elementwise, it can be applied locally. An all-gather then concatenates the output shards so every rank has the full activation needed by the next layer. The example repeats this communication pattern through the MLP layers.

The backward pass has a related communication pattern: the lecture describes reduce-scatter as the counterpart to forward all-gather, returning or combining gradient pieces across ranks. A plain local `.backward()` does not invent the distributed computation; the sharding and communication must be implemented or provided by a distributed framework.

Tensor parallelism partitions model computation and parameter storage, but it communicates at layer boundaries. Because activation communication can happen repeatedly and involves sizable tensors, it generally benefits from fast links within a node, such as NVLink. Row-parallel layouts are another option, but are outside this lecture's worked example.

## 8. Pipeline parallelism

In **pipeline parallelism**, each rank owns a consecutive subset of the model's layers. A batch enters the first stage, whose output activations are sent to the next stage, and so on. Each stage keeps the full dimensions for the layers it owns, rather than a shard of every layer.

If a stage waits for one batch to travel through all stages before starting another, some GPUs sit idle. These idle intervals are **pipeline bubbles**. Splitting a batch into **micro-batches** lets stages work on different pieces of the batch at the same time and reduces bubbles. The lecture's simple sketch uses point-to-point send and receive between neighboring stages.

Communication and computation can also overlap: while a stage computes one micro-batch, it can transfer another. Overlap requires asynchronous operations and careful synchronization. The same principle applies to data parallelism: gradient communication can begin as soon as portions of the backward pass produce their gradients, rather than waiting until all computation is complete.

Pipeline parallelism can tolerate slower links than tensor parallelism because communication occurs between stages rather than at every layer boundary. Its efficiency depends on stage balance, micro-batch scheduling, and minimizing idle time.

## 9. Choosing and combining parallelism

The best strategy depends on model size, batch size, and hardware topology:

- Use **data parallelism** to process separate data shards while keeping full model replicas. It is simple, but replicates model state and needs gradient synchronization.
- Use **tensor parallelism** to divide large layers across ranks. It reduces per-rank parameter and compute load, but needs frequent, fast communication.
- Use **pipeline parallelism** to assign layer ranges to ranks. It can span slower links, but needs scheduling to limit bubbles and communication waits.
- Use **expert parallelism** to distribute MoE experts and route tokens, with all-to-all communication.
- Use **sequence parallelism** to divide sequence positions for some computations, such as attention.

These methods can be combined, for example tensor parallelism within a node and data or pipeline parallelism across nodes. Data parallel scaling is also limited by the **critical batch size**: beyond a point, increasing the global batch may provide diminishing training benefit, making other ways to use compute more attractive.

## 10. Takeaways

- Multi-GPU training is a problem of coordinating compute and data movement across a hierarchy of links.
- Collective operations provide reusable communication patterns; all-gather, reduce-scatter, and all-reduce recur throughout distributed training.
- DDP replicates model state and averages gradients, while tensor and pipeline parallelism partition different parts of the model computation.
- Communication cost and hardware topology should shape the parallelization strategy. Frequent tensor-parallel exchanges favor high-bandwidth links; pipeline stages can work across slower connections if bubbles are controlled.
- Replication, sharding, recomputation, and communication overlap are resource trade-offs. The right balance depends on memory limits, compute, and the communication path.
