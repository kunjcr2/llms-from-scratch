# Sizing Large-Scale RL: Rollouts, Inference, and Async Training

Structured notes from the user-supplied Baseten discussion with Philip (inference) and Paras (training), covering 00:00–1:09:44. No source URL was supplied. Model names, hardware rates, and product performance below are assumptions or speaker-reported claims from that transcript, not independently verified benchmarks or current product specifications.

**Main idea:** size the system around completed rollout throughput. Allowing individual rollouts to span multiple policy updates can enable more efficient inference, trading policy freshness for lower compute requirements.

Related: [RL for LLMs](17_rl_for_llms.md), [GRPO](20_grpo.md), and [inference optimization](../../optimization/06_vllm_inference.md).

## 1. Workload and prerequisites (00:00–06:49)

The example is full fine-tuning a roughly 750B-parameter model, called **GLM-5.3** in the transcript, for general computer use. One task asks an agent to use Blender to create a wrench that fits and turns a screw in a simulated environment.

Before scaling, prepare:

- Reproducible RL environments, thousands of task instances, and evaluators that assign full or partial rewards.
- Small experiments to select a base model and estimate task difficulty, group size, batch size, token lengths, and tool latency.
- A comparison of LoRA and full fine-tuning on the actual task distribution.

The speakers choose full fine-tuning after assuming LoRA experiments were insufficient for broad computer-use behavior. LoRA constrains updates to a low-rank parameterization; this does **not** mean it can learn only a fixed number of ideas or cannot support general tasks. Treat the choice as empirical.

| Quantity | Assumption |
| --- | --- |
| Total parameters | 750 billion |
| Tokens per rollout | 200,000 |
| Input / output split | 160,000 / 40,000 |
| Tool calls per rollout | 100 |
| Tool execution time | 5 seconds per call |
| Tasks per batch | 64 |
| Rollouts per task / GRPO group | 16 |
| Total rollouts per batch | 1,024 |
| Target policy-update interval | 600 seconds / 10 minutes |
| Hardware allocation unit | 8 B200 GPUs per node |

The transcript describes latency assumptions as p50 values. These are representative planning inputs: a sum of medians is not generally the median or mean of the total. Real capacity planning needs measured distributions and tail behavior.

## 2. What a rollout contains (06:49–16:46)

| Component | Responsibility |
| --- | --- |
| Orchestrator / agent harness | Select tasks, initialize environments, route model and tool calls, collect traces, invoke evaluators, and schedule training data |
| Inference servers | Serve the current policy and generate actions / tool calls |
| Sandboxes | Hold the operating system, applications, task files, and evolving environment state |
| Trainer | Consume rewarded trajectories, compute the learning objective, and update model weights |

A task data point combines a reusable environment, task-specific state and goal, and an evaluator. For the Blender example, evaluation might inspect whether the wrench fits, whether it works, and how much material it uses.

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant S as Sandbox
    participant I as Inference
    participant T as Trainer
    O->>S: Initialize environment and task state
    loop Until completion or limit
        O->>I: Prompt and observations
        I->>O: Action or tool call
        O->>S: Execute tool call
        S->>O: Observation and updated state
    end
    O->>S: Evaluate result through protected evaluator
    S->>O: Reward and artifacts
    O->>T: Grouped traces, rewards, policy metadata
    T->>I: Publish updated policy
```

A completed rollout includes the trajectory, relevant final state or artifacts, and reward. Sixteen stochastic rollouts on one task form a GRPO group: relative rewards provide the signal to reinforce better trajectories and discourage worse ones. The trainer combines groups across tasks into an update.

### Keep the harness outside agent-controlled state (11:58–14:05)

The transcript places orchestration outside the sandbox so an agent cannot simply inspect and edit its own harness to alter outcomes. Expose a constrained tool API instead. Protect evaluation logic and authoritative reward state as well, even if evaluation runs in a sandbox or separate evaluation instance. Moving the harness alone does not eliminate reward hacking.

## 3. Fleet demand and update cadence (16:53–28:23)

A 10-minute update cadence gives about 50 updates in 8 hours 20 minutes, providing an overnight experimental signal. This is the discussion's research target, not a universal optimum.

Using the exact assumptions rather than the transcript's rounded 200M-token batch:

```text
Rollouts per update = 64 × 16 = 1,024
Tokens per update   = 1,024 × 200,000 = 204,800,000
Token throughput   = 204,800,000 / 600 = 341,333 tokens/s
Input throughput   = 1,024 × 160,000 / 600 = 273,067 tokens/s
Output throughput  = 1,024 × 40,000 / 600 = 68,267 tokens/s
Completion rate    = 1,024 / 600 = 1.707 rollouts/s
```

The talk rounds these to about 330K total, 266K input, 66K output tokens/s, and about two rollouts/s. Use consistent exact values when comparing configurations.

The speakers choose 8×B200 nodes as a planning unit. Their reasoning emphasizes model memory, availability, and latency. Wider NVLink domains can help expert parallelism, while sandbox tool traffic need not share the trainer's high-bandwidth fabric. Placement still depends on actual network traffic and latency.

## 4. Trainer: throughput plus memory (28:23–35:53)

Assume a measured, workload-specific training rate of **4,000 tokens/s/GPU**, normalized across the distributed trainer:

```text
Throughput requirement = 341,333 / 4,000 = 85.33 GPUs
Whole-node allocation  = 11 × 8 = 88 GPUs
```

This rate must use the same token accounting as the demand calculation. Generated tokens may be the only tokens carrying policy loss, while prompt tokens still incur forward computation. Sequence packing, training passes, reference-policy computations, and recomputation can change the effective rate.

### Static Adam state estimate

| State | Precision | Bytes per parameter |
| --- | --- | ---: |
| Master weights | FP32 | 4 |
| First moment | FP32 | 4 |
| Second moment | FP32 | 4 |
| Gradients | BF16 | 2 |
| Model weights | BF16 | 2 |
| **Total** | | **16** |

```text
Static state = 750B × 16 bytes = 12 TB (decimal)
At 180 GB usable/GPU: 12,000 / 180 = 66.67 GPUs
Integer lower bound: 67 GPUs; whole-node allocation: 72 GPUs
```

The transcript's roughly 66 GPUs is a rounded estimate. This is only a static-state lower bound under ideal sharding: activations, communication buffers, temporary allocations, and any extra models need additional memory. Optimizer offload can reduce GPU residency but adds CPU-memory and transfer requirements.

The throughput estimate gives 88 GPUs, above the static lower bound. That is a useful first check, not proof that the full training configuration fits. The speakers mention optional headroom around 20%; the totals below do not include it.

For comparison, idealized FP4 inference weights alone occupy 375 GB. Quantization metadata, runtime buffers, and KV cache increase that. The talk's suggestion to reserve roughly twice the weight footprint is a heuristic; KV memory needs depend on architecture, context length, and concurrency.

## 5. Inference: prefill and decode (36:02–44:24)

The example separates prefill and decode workers. At an assumed **10,000 prefill tokens/s/GPU**:

```text
Prefill GPUs = 273,067 / 10,000 = 27.31
Allocation   = 32 GPUs / 4 nodes
```

Multi-turn prefix caching can reduce repeated prefill work, but the 160K input-token budget must specify whether it counts newly processed tokens or repeated prompt prefixes. Do not apply a cache discount twice. Policy changes can also require KV-cache invalidation or recomputation.

### Why a synchronous rollout needs fast decode

If each rollout must finish within 600 seconds, and its tool calls execute serially:

```text
Tool time             = 100 × 5 = 500 seconds
Remaining decode time = 600 − 500 = 100 seconds
Per-rollout decode    = 40,000 / 100 = 400 tokens/s
```

This leaves no allowance for prefill latency, queueing, evaluation, network delays, or weight updates. It is an optimistic latency budget. A fully synchronous collect-then-train loop must also budget training separately rather than give both stages the entire 600 seconds.

The discussion assumes the following illustrative inference frontier:

| Serving configuration | Tokens/s per active sequence | Aggregate output tokens/s/GPU |
| --- | ---: | ---: |
| Low latency | 400 | 165 |
| High throughput | 25 | 700 |

Aggressive tensor parallelism, smaller batches, and speculative decoding can favor per-sequence speed. Larger batches and suitable expert parallelism can favor aggregate throughput. These rates are assumed benchmark points, not guarantees for all models or deployments.

At the low-latency point, the decode fleet needs `68,267 / 165 = 413.74` GPUs, rounded to **416 GPUs / 52 nodes**.

## 6. Async RL: separate rollout duration from update interval (44:24–54:29)

The trainer needs completed data at the target rate; an individual rollout need not finish within one update interval. At 25 output tokens/s per active sequence:

```text
Decode duration  = 40,000 / 25 = 1,600 seconds
Rollout duration = 1,600 + 500 = 2,100 seconds = 35 minutes
Decode GPUs      = 68,267 / 700 = 97.52
Allocation       = 104 GPUs / 13 nodes
```

After pipeline warm-up, enough concurrent rollouts can sustain the completion rate. Little's law gives a useful concurrency estimate:

```text
In-flight rollouts = completion rate × rollout duration
                   = (1,024 / 600) × 2,100 = 3,584
```

This is logical rollout concurrency, not a requirement for 3,584 simultaneously active sandbox CPUs. Suspended state, KV caches, and queueing still need capacity.

### Policy staleness and learning quality

A 35-minute rollout spans about 3.5 update intervals. The transcript allows later turns to use newly published policies, producing a trajectory from multiple policy versions. Async systems can instead pin a rollout to one policy; mixed-policy trajectories are one design choice, not the definition of async RL.

Useful implementation requirements include:

- Retain behavior-policy log probabilities and policy-version metadata at the granularity required by the learning algorithm.
- Assemble complete GRPO groups and handle stragglers without silently biasing task selection.
- Bound staleness and choose an objective / correction strategy appropriate for off-policy data; vanilla on-policy assumptions do not automatically carry over.
- Measure reward improvement per unit time and cost. Equal token throughput does not imply equal learning progress.
- Account for pipeline warm-up, weight publication, cache handling, and failures.

### Fleet comparison with consistent arithmetic

| Component | Low-latency rollout setup | Async high-throughput setup |
| --- | ---: | ---: |
| Trainer | 88 GPUs | 88 GPUs |
| Prefill | 32 GPUs | 32 GPUs |
| Decode | 416 GPUs | 104 GPUs |
| **Total** | **536 GPUs / 67 nodes** | **224 GPUs / 28 nodes** |

The whole-node estimate reduces GPU count by **58.2%**. The transcript's shorthand is roughly **500 → 200 GPUs**, or **60%**, folding away smaller terms such as prefill. Cost reductions track GPU counts only under equal pricing and comparable operating duration; learning efficiency and CPU, storage, and network costs also matter.

## 7. Baseten architecture described in the talk (54:36–1:04:01)

These are product descriptions and performance claims from the supplied transcript:

| Primitive | Role described by the speakers |
| --- | --- |
| Training Jobs | Run trainer code and optionally orchestration on its host CPUs, with images, shared storage, and fault-tolerance support |
| Managed rollouts | Serve policies and prepare / apply weight updates; described as built on SGLang with custom patches |
| Baseten Sandboxes | Execute tools in isolated environments; the talk associates these with Blaxel |
| MCM | Spread inference across multiple clusters, potentially with different GPU types and geographic constraints |
| Baseten Delivery Network (BDN) | Distribute update artifacts through optimized network pathways |

The architecture decouples the trainer cluster from rollout inference capacity. The speakers also describe using an external trainer with Baseten inference.

### XOR deltas for weight synchronization (57:11–1:01:15)

Rather than transfer every byte of a policy checkpoint, compare two identically serialized versions:

```text
delta     = old_weights XOR new_weights
new_weights = old_weights XOR delta
```

XOR alone does not shrink the payload. If the resulting bit pattern is sparse or otherwise compressible, lossless compression can reduce transfer size. The receiver must have the exact expected base version, decompress and apply the delta, then verify the reconstructed weights before switching traffic.

The speakers report roughly 0.1–2% bit changes, illustrate a compressed delta of 14 GB against a 700 GB transfer, and say some observed deltas were around 1 GB. These are workload-dependent claims: a bit-flip fraction does not directly equal the compressed-size fraction. The transcript's spoken compression percentages are inconsistent; 700 GB → 14 GB is a **50× size reduction**, not “50% compression.”

Keeping updates compact can relax the requirement that training and inference share one tightly connected cluster. Within-cluster model parallelism still has its own communication requirements. Serialization, quantization, update frequency, and compression overhead determine whether deltas help in practice.

### Claimed sync and distribution performance (1:01:18–1:04:01)

The talk reports **under 30 seconds** from update upload to serving and **under one second** of inference pause, by preparing updates before switching. It also reports BDN bandwidth up to roughly **10 GB/s**. These figures describe the speakers' setup; they are not measured or guaranteed by these notes.

## 8. Sandbox suspend / resume (1:04:01–1:08:25)

At the high-throughput inference point, an average turn has:

```text
Output per turn   = 40,000 / 100 = 400 tokens
Inference time    = 400 / 25 = 16 seconds
Tool execution    = 5 seconds
Active duty cycle = 5 / (16 + 5) = 23.8%
```

Without suspension, a sandbox spends about 76% of its wall time waiting for inference. Suspending it between executions can free active CPU capacity while preserving the rollout's state.

The speakers claim roughly **25 ms resume time**, over **98% active utilization while online**, and approximately **4× lower sandbox cost**. Ignoring overhead and retained-state charges, the duty-cycle calculation suggests an idealized `21 / 5 = 4.2×` reduction in active runtime. Actual savings depend on suspend overhead, storage, memory retention, billing, and application compatibility.

## 9. Reusable sizing worksheet (1:08:31–1:09:44)

Let `B = tasks × group_size`, `S = update interval`, `I = input tokens/rollout`, `O = output tokens/rollout`, `C = tool calls`, `L = tool latency`, and `r = output tokens/s/sequence`.

```text
Rollout completion rate = B / S
Trainer token demand    = B × (I + O) / S  [match benchmark accounting]
Prefill token demand    = B × I / S        [use actual uncached work]
Decode token demand     = B × O / S
Rollout duration        ≈ C × L + O / r    [plus other critical-path time]
In-flight concurrency   ≈ (B / S) × rollout duration
GPU count per stage     ≈ stage token demand / measured per-GPU throughput
Whole-node GPU count    = 8 × ceil(GPU count / 8)
Static training memory  ≈ parameters × bytes of resident state/parameter
```

Benchmark the complete workload, then check memory, topology, tails, and learning quality. The central systems lever is the interaction between inference throughput and acceptable policy staleness: cheaper rollout tokens are useful when they still produce effective training signal.
