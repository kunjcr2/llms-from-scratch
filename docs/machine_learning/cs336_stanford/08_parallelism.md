# 8. Parallelism

This lecture develops the parallel training strategies introduced in [lecture 7](07_parallelism.md). The problem is to provide enough compute and memory for a large model while keeping communication from leaving accelerators idle. A practical solution usually combines several strategies, each matched to a different part of the network topology.

## 1. Hardware and communication constraints

- Scaling requires **more compute** than one accelerator supplies and **more memory** than one accelerator holds. Sharding addresses memory; concurrent work addresses compute, but both require communication.
- Communication within a node is generally faster than communication between nodes. The lecture uses collective operations such as all-reduce, reduce-scatter, all-gather, and all-to-all rather than packet-level details.
- An all-reduce can be decomposed into **reduce-scatter followed by all-gather**. This matters because a training algorithm may use the two phases for different purposes while moving roughly the same amount of data as one all-reduce.
- The lecture contrasts a TPU toroidal mesh, with regular neighbor links, against the more flexible, hierarchical GPU network. Regular, predictable tensor communication can map well to a mesh; irregular MoE routing benefits from flexible connectivity. The speaker notes that newer TPU networking is changing this distinction.
- Topology, bandwidth, latency, and model communication pattern jointly determine the useful parallelism strategy. A method that works well within a node can perform poorly across nodes.

## 2. Data parallelism and its memory limit

With ordinary data parallelism, each of `M` workers holds a complete model and processes `B/M` examples from a global batch of size `B`. Workers combine gradients before applying the same update. This scales useful computation if each worker has enough data, but it replicates parameters, gradients, and optimizer state. It does not reduce the per-worker memory needed for model state.

Training memory is larger than parameter memory alone. Gradients need storage, mixed-precision training may keep a higher-precision weight copy or accumulator, and Adam keeps first and second moments. The lecture uses about **16 bytes per parameter** as an illustrative rule of thumb for model and optimizer state, while emphasizing that the exact figure depends on precision and implementation. Activations add a separate, potentially large, dynamic cost.

Data parallelism also consumes batch size: more data-parallel workers mean fewer examples per worker at a fixed global batch. Increasing the global batch indefinitely is not a general solution. Beyond a workload-dependent **critical batch size**, additional examples in one update give diminishing benefit compared with taking more updates.

## 3. ZeRO: shard data-parallel state

ZeRO progressively shards the model state that ordinary data parallelism replicates. Let `P` denote the number of parameters and `N` the number of workers. The following communication comparison uses the lecture's approximate per-worker traffic, in units of a parameter-sized tensor; it omits latency and implementation details.

| Method | Persistent state sharded across workers | Main communication per update | Memory consequence |
| --- | --- | --- | --- |
| Ordinary data parallelism | None | Gradient all-reduce, roughly `2P` | Every worker keeps the complete model and optimizer state. |
| ZeRO stage 1 | Optimizer state | Gradient reduce-scatter, then updated-parameter all-gather; roughly `2P` total | Large optimizer state is divided by `N`. |
| ZeRO stage 2 | Optimizer state and gradients | The same two collective phases, roughly `2P` total | Full gradients need not be stored persistently. |
| ZeRO stage 3 / FSDP | Optimizer state, gradients, and parameters | Parameter all-gather for forward, parameter all-gather for backward, and gradient reduce-scatter; roughly `3P` | Full parameters exist only temporarily for the layer being computed. |

### Stage 1: shard optimizer state

Each worker computes gradients on its own data, but owns only a slice of optimizer state and is responsible for updating the corresponding parameter slice. A reduce-scatter sums gradients and delivers each worker the slice it needs. After local updates, an all-gather replicates the updated parameters for the next forward pass. The reduce-scatter and all-gather replace the baseline gradient all-reduce, so the lecture treats stage 1's communication volume as essentially unchanged while optimizer memory falls.

### Stage 2: also shard gradients

During the backward sweep, a worker can reduce-scatter each layer's gradients as soon as they are computed and free the local full-gradient buffer when it is no longer needed. This avoids materializing a persistent full gradient vector. The total data communicated remains approximately the same as stage 1; the difference is when gradients are sent and released.

### Stage 3 / FSDP: also shard parameters

Each worker still executes the entire model on its own data, unlike pipeline parallelism. It stores parameter shards and gathers a layer's full weights just before that layer's forward computation. It can then discard those temporary weights. During backward it gathers the weights again, computes gradients, reduce-scatters them to their owners, and discards the temporary weights again. The owners update their parameter shards.

This adds one parameter all-gather relative to stages 1 and 2. FSDP hides some of the extra time by **prefetching** the next layer's weights on a communication stream while computing the current layer. Near-zero visible overhead is possible when computation is long enough to cover communication, but it depends on workload and network speed. Per-layer collectives are more numerous, yet each carries only that layer's portion of the model, so total transferred bytes do not multiply by the number of layers.

ZeRO chiefly addresses **model state**. It does not, by itself, eliminate the memory needed for activations, and its data-parallel degree remains constrained by useful batch size.

## 4. Pipeline parallelism: split layers

Pipeline parallelism places consecutive layers on different workers. Forward activations travel to the next stage; activation gradients travel back during backward. Unlike FSDP, workers compute different parts of the model, so the communicated tensors are activations rather than repeatedly gathered parameters.

With only one micro-batch, most stages wait while a single stage works. These idle periods are **pipeline bubbles**. Splitting a batch into many micro-batches lets different stages work concurrently. Bubble fraction falls as the number of micro-batches grows relative to the number of stages, so pipeline parallelism needs enough batch work to fill the pipeline. More stages without enough micro-batches can sharply reduce utilization.

The method remains valuable because each stage exchanges activations mainly with its neighbor. Communication is point-to-point and scales with activation size, approximately `batch × sequence length × hidden size` at a boundary, rather than with all parameters. It is therefore a common way to split a model across slower inter-node, pod, or data-center links. It composes with data parallelism.

Scheduling can reduce bubbles further. In the backward pass, **input-gradient propagation** is on the dependency path for the previous pipeline stage, whereas **weight-gradient computation** can be deferred. A zero-bubble schedule prioritizes the former and fills otherwise idle slots with the latter. Its benefit depends on the relative work and memory demands of the two computations.

## 5. Tensor parallelism: split layer width

Tensor parallelism divides matrix multiplications among workers. For a Transformer MLP, a column-wise split of the up-projection gives each worker some output features; an elementwise nonlinearity can run locally. A complementary row-wise split of the down-projection produces partial outputs that are summed across workers. Attention input projections and output projections use analogous splits. Small operations such as layer normalization and routing logic are often replicated.

The forward and backward collectives are dual: where forward combines partial outputs, backward must combine the corresponding input-gradient contributions. Correct distributed autograd must implement both directions, not merely split the forward matmul.

Tensor parallelism avoids pipeline bubbles and reduces parameter storage per worker, but it communicates activations at many layer boundaries. Too many shards also make each local matmul small enough to hurt accelerator utilization. On typical GPU clusters the lecture recommends keeping tensor-parallel groups on the fastest links, often within one node and around eight GPUs. A TPU mesh can make a different balance practical because its regular links suit predictable partitioning.

## 6. Activation memory and sequence parallelism

Peak memory includes parameters, optimizer state, activations saved during forward, and gradients created during backward. It can occur early in backward, when many forward activations are still resident and gradient buffers have appeared. For long sequences, activation storage can exceed model-state storage, so parameter sharding alone may be insufficient.

The lecture's activation accounting uses `s` for sequence length, `b` for batch size, `h` for hidden width, `a` for attention heads, and `t` for tensor-parallel degree. A representative unsharded per-layer term is about `34sbh`, plus an attention term that grows with `a`, `s`, and the quadratic attention matrix. These are architecture- and implementation-specific estimates, not universal byte counts.

Tensor parallelism divides the large MLP and attention components by `t`, but leaves roughly `10sbh` of layer-normalization, dropout, residual, and other replicated activations. **Sequence parallelism** shards these remaining lightweight activations over the sequence dimension among the same tensor-parallel workers. It all-gathers when a full activation is needed and reduce-scatters when the result can again be stored sharded. Forward and backward use the collectives in reverse roles.

With tensor plus sequence parallelism, the lecture's accounting makes the main activation terms scale roughly as `1/t`. Recomputation, as in FlashAttention, can remove stored quadratic attention intermediates, giving the lecture's rough `34sbh/t` activation term under its assumptions. Recomputing MLP activations is also possible but usually costs much more compute. The calculation is useful for memory planning alongside parameters, gradients, and optimizer state.

**Sequence parallelism** here is an adjunct to tensor parallelism for otherwise replicated activations. **Context parallelism** or ring attention is a different technique: it distributes a long context's attention work and activations across devices, exchanging needed pieces in a ring-like pattern. It becomes especially useful for long-context training or serving.

## 7. Expert parallelism for MoE layers

In a mixture-of-experts model, expert parallelism assigns different feed-forward experts to different workers. A router sends each token to its chosen experts and later returns their outputs. This shards MoE parameters and work while communicating only the selected token activations. Compared with tensor-sharding each expert's matrices, it can retain larger local matmuls and avoid sending dense activations for every expert.

The cost is repeated, latency-sensitive **all-to-all token dispatch**. Experts must wait for their tokens, and uneven routing can leave workers imbalanced. The lecture points to specialized low-level dispatch libraries as evidence that efficient expert parallelism needs careful networking and GPU implementation.

Expert parallelism only divides the MoE feed-forward layers; attention still needs another strategy. Applying high tensor parallelism indiscriminately to both attention and experts can make expert matmuls too small. Systems can therefore choose different tensor-parallel degrees for attention and MoE layers, though this complicates their composition with data parallelism. The lecture also notes that nesting expert groups within data-parallel groups can constrain the available expert-parallel degree.

## 8. Combining the strategies

No single method dominates. FSDP is relatively simple and saves model-state memory but leaves activations and uses data-parallel batch capacity. Tensor and expert parallelism reduce parts of the model and its activations but need fast, frequent communication. Pipeline parallelism tolerates slower links but needs enough micro-batches to keep stages busy. Context parallelism helps when sequence length becomes the binding memory constraint.

A practical sizing procedure from the lecture is:

1. Estimate model-state and activation memory, compute per layer, and communication volume for the available links.
2. Use tensor parallelism for dense layers or expert parallelism for MoE layers on fast links as needed to fit and run efficiently.
3. Add pipeline stages or FSDP across further devices until the model fits, placing point-to-point pipeline communication on slower links where useful.
4. Allocate remaining devices to data parallelism while keeping the global batch in a useful optimization regime. Use micro-batches and gradient accumulation to improve utilization when appropriate.
5. Benchmark the actual combination: the useful boundary is whether communication can be overlapped with enough computation, and topology and kernel sizes can overturn a simple rule of thumb.

The lecture cites several configurations to show the mix is workload-dependent. OLMo 7B is an example of FSDP scaling for a smaller dense model. Llama 3 405B used tensor parallelism of 8, pipeline parallelism of 16, and data parallelism of 128 during its main pretraining phase, then increased context parallelism for long-context extension. DeepSeek V3 used a large, 64-way expert-parallel domain spanning multiple nodes, supported by specialized scheduling and communication. MoE configurations may retain some tensor parallelism for attention even when experts are separately sharded. These are examples to analyze, not fixed recipes for another cluster.

Finally, large distributed jobs need fault recovery as well as fast steady-state execution. The lecture notes repeated GPU failures during Llama 3 405B training; efficient parallelism is only useful if training can survive and resume after such failures.
