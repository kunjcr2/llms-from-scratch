# 4. Advanced Architectures

This lecture studies two ways to extend the standard decoder-only Transformer:

1. Replace or supplement full attention so that long contexts are cheaper.
2. Replace a dense MLP with a mixture of experts (MoE), increasing parameter count without activating every parameter for every token.

The common theme is that asymptotic complexity is only part of the story. Memory traffic, communication, hardware utilization, expressiveness, and training stability all determine whether an architectural idea works in practice.

## 1. Controlling attention cost

Full self-attention creates an all-to-all interaction among the `n` sequence positions. The attention score matrix therefore has a quadratic dependence on sequence length. This becomes increasingly important as context windows grow: at shorter lengths, the feed-forward network may dominate compute, but attention eventually outgrows it.

There are three broad ways to control the cost:

- Use local attention or a hybrid of local and global layers. For example, global attention only once every several layers can preserve paths for information to mix globally while making most layers cheaper.
- Improve the implementation. FlashAttention rearranges the computation to reduce memory transfers and avoids materializing the full attention matrix. It does not change the quadratic asymptotic complexity, but constant-factor improvements can be large, including roughly 2x speedups and the ability to run cases that do not fit with a naive implementation.
- Change the sequence operation itself, using a state-based or sparse mechanism with a milder dependence on context length.

The systems lesson is important: a linear algorithm with poor memory behavior can lose to a well-engineered quadratic algorithm at realistic sequence lengths. Conversely, constant factors are not enough for extremely long contexts, where a different dependence on `n` is needed.

## 2. Linear attention

Ignoring the softmax for the moment, standard attention can be written as:

```text
Y = (Q K^T) V
```

With sequence length `n`, key/query dimension `d_k`, and value dimension `d_v`, forming `QK^T` has a term proportional to `n^2 d_k`. Matrix multiplication is associative, so the parentheses can instead be changed:

```text
Y = Q (K^T V)
```

Now `K^T V` is a `d_k x d_v` state, and the dominant sequence-dependent term is roughly `n d_k d_v` rather than `n^2 d_k`. The hidden dimensions are usually thousands or tens of thousands, not millions, so this is much more favorable when `n` is extremely large.

The reordering also reveals an RNN form. Processing positions from left to right, maintain a state:

```text
S_t = S_{t-1} + k_t v_t^T
y_t = q_t S_t
```

The dense form is parallel and therefore suitable for training. The recurrent form carries a fixed-size state and is suitable for autoregressive inference. Linear attention thus has a useful training/inference duality: parallel matrix operations during training and constant-size state updates during decoding.

This basic formulation is not a complete replacement for softmax attention. It loses some of the expressive behavior of the all-to-all normalized interaction, and practical high-performing systems generally use a hybrid. For example, a stack may contain several linear-attention layers for every full softmax-attention layer. Such a model has mostly linear context dependence, while occasional full-attention layers provide stronger global interactions. Fully linear attention has not yet been established as the universal frontier recipe.

## 3. State-based variants

### Gated state updates and Mamba-2

The basic linear-attention recurrence always carries its state forward. A useful extension is to learn when information should be retained or forgotten, as in an LSTM. Introduce an input-dependent gate `gamma_t`:

```text
S_t = gamma_t * S_{t-1} + k_t v_t^T
```

Here `gamma_t` depends on the current input, not on the previous state. That distinction preserves the efficient duality: the operation can still be expressed as a parallel computation for training or a recurrence for inference. Mamba-2 can be understood mechanically as a gated and more expressive extension of linear attention, even though it is motivated from state-space-model theory.

### Gated delta-style updates

The recurrence can be extended further as long as the additional terms are input-dependent rather than state-dependent. This lets the model make richer updates while retaining a parallel training form and a serial inference form. Gated delta-net-style models are an example of this design space.

The main trade-off is expressiveness. Full attention can directly preserve and compare arbitrary items in the context. A finite state must compress the past, so a small state can lose information. Increasing the state size reduces this loss but also reduces the computational and memory advantage. The useful question is therefore not simply “is the layer linear?” but “how much information can the state retain for the workload and state budget?”

## 4. Sparse attention by learned selection

Another approach is to keep attention’s expressive computation but apply it to a selected subset of tokens. A lightweight indexer scores positions and chooses the top `k`; full attention is then computed only over the selected positions.

Conceptually:

```text
indexer(Q, K) -> top-k positions
attention(Q, K[top-k], V[top-k]) -> output
```

DeepSeek-style sparse attention uses a cheap indexer, often based on low-dimensional or lower-precision query/key interactions, followed by the more accurate attention calculation on the selected tokens. The indexer itself may still inspect the full context and therefore is not strictly linear. The gain comes from making the indexer lightweight and bounding the expensive full-attention stage to a small `k`.

This is a systems optimization as much as an asymptotic one: a quadratic operation on a much smaller set can be practical, especially when its constant factors and precision are controlled. Selection can often be introduced during long-context extension rather than used throughout initial pretraining. A normal Transformer is pretrained first, then a long-context stage teaches it to work with the sparse indexer.

Sparse selection has a useful precision split: low precision can be acceptable for ranking candidate positions, while the final weighted combination can use higher precision. Very low precision for the full softmax can be more problematic because underflow, overflow, and small differences in logits affect normalization.

State-based layers and sparse attention make different compromises. State-based layers have a fixed-size memory and can lose information through compression; sparse attention retains direct attention to selected tokens but pays for an indexer and can miss an important position. Future systems may combine these mechanisms with retrieval, context compaction, and other post-training strategies that let the model manage its own context.

## 5. Mixture-of-experts basics

An MoE replaces a dense feed-forward network with multiple expert feed-forward networks plus a router. If there are four experts, each the size of the original MLP, the model has roughly four times as many MLP parameters, but a token may activate only one or a few experts.

The central mental model is:

> Increase total parameters without paying the compute cost of activating all parameters for every token.

For a fixed active parameter count or similar FLOP budget, increasing the number of sparse parameters often improves language-modeling and downstream performance. MoEs can therefore provide better quality per training or inference FLOP, although they introduce routing, communication, memory, and optimization complications.

An MoE is not necessarily a collection of semantically named specialists. Visualizations often show routing preferences for punctuation, symbols, or language-specific character patterns, but experts should not generally be interpreted as clean “legal,” “medical,” or “news” modules. They are learned computation branches shaped by the router and training dynamics.

## 6. Routing choices

The router produces a score for each token-expert pair. The most common design is a small learned linear projection:

```text
s_{t,i} = x_t dot w_i
g_t = softmax(TopK(s_t))
```

The selected gate weights determine how much each chosen expert contributes to the output. This router is lightweight and is used in many major MoE families.

Several alternatives exist:

- **Token choice:** each token chooses its top `k` experts. This is the dominant practical design.
- **Expert choice:** each expert chooses its preferred tokens. It can work, but token choice has generally shown stronger and easier-to-obtain results.
- **Hash routing:** hash tokens or representations to experts without a learned router. It can provide gains, but usually below learned TopK routing.
- **Reinforcement-learning routing:** treat routing as a policy or bandit problem. This is conceptually natural because the model does not observe every counterfactual expert, but RL adds variance and overhead and is not the standard recipe.
- **Global assignment:** solve an assignment problem over token-expert scores. This can optimize assignments globally but is too expensive for usual large-scale deployment.

### Shared and fine-grained experts

DeepSeekMoE introduced a widely adopted design with both shared and fine-grained experts:

- Split the original expert capacity into more, smaller experts.
- Route each token to a small number of conditional experts.
- Run one or more shared experts for every token, bypassing the router.

Shared experts handle common processing, allowing routed experts to specialize more. Fine-grained experts provide more routing choices at a comparable active budget. The design has been widely adopted, although controlled studies do not completely agree on how much shared experts help; the benefit is workload- and configuration-dependent.

Shared experts do not provide the same parallelization savings because every activation uses them. They can be replicated across devices to reduce communication, trading memory for lower communication cost.

## 7. Training MoEs

Sparse routing introduces a non-differentiable TopK decision and means that the model does not directly observe all possible expert choices. Several approaches are possible:

1. Use reinforcement learning for the routing policy.
2. Add stochastic perturbations to scores so close experts are explored and ties are broken.
3. Use ordinary backpropagation with carefully designed balancing heuristics.

The third approach is the standard practical solution. Stochastic routing noise can encourage exploration and make experts more robust, but later ablations suggest that it is not always necessary and can hurt stability or final quality.

### Expert collapse

Without an intervention, a positive-feedback loop can cause expert collapse:

1. A few experts are selected early.
2. Those experts receive more training signal.
3. Their scores improve, so they are selected even more often.
4. Other experts become starved and their parameters are barely trained.

The result is that the nominally large MoE wastes most of its experts. Load-balancing losses counteract this rich-get-richer dynamic.

### Auxiliary load-balancing loss

For expert `i`, let `F_i` be the fraction of tokens dispatched to it and `P_i` be the total router probability mass assigned to it. A common auxiliary objective is proportional to:

```text
L_balance = c * sum_i F_i P_i
```

The exact coefficient and normalization vary. The useful interpretation comes from the gradient: an expert that already receives many tokens gets a stronger push to reduce its probability mass. The loss therefore discourages popular experts from becoming even more popular.

Balancing may be needed at two levels:

- **Per expert:** use the available experts evenly enough that parameters are not wasted.
- **Per device:** ensure that the machines holding the experts receive similar traffic, avoiding communication and utilization bottlenecks.

Removing the balancing loss can be catastrophic: training loss worsens and most tokens may route to only a couple of experts. However, perfect uniformity is not necessarily desirable. The balancing coefficient should be large enough to prevent collapse without erasing useful routing preferences.

DeepSeek v1/v2 use expert and device balancing losses. DeepSeek v3 reduces reliance on auxiliary losses with per-expert biases and online adjustment, but still needs safeguards against severe imbalance. The broader pattern is that simple non-differentiable TopK routing can work when positive reinforcement for useful experts is balanced by explicit utilization constraints.

## 8. MoE systems and stability

MoEs add another axis of parallelism: **expert parallelism**. Data parallelism splits examples, model parallelism splits model computation or parameters, and expert parallelism places different experts on different devices. Combining these forms lets a system scale beyond the limit of any one strategy.

Routing creates communication: activations must be sent to the devices containing the selected experts and returned afterward. Practical implementations therefore care about:

- balancing traffic across devices, not just across experts;
- using larger, fused or structured-sparse matrix multiplications instead of many tiny matmuls;
- exploiting GPU support for block or structured sparsity;
- reducing the activation dimension before all-to-all communication when communication dominates.

The router itself contains a softmax, so it has the same numerical risks as other exponential normalizations. Common safeguards include computing the router in FP32 and adding a z-loss to discourage extreme normalizers. Router stability matters because a failure there affects routing, capacity, and the entire expert computation. MoEs can also overfit during fine-tuning because their total parameter count is large; fine-tuning attention or non-MoE layers, using more data, or retraining the experts can be safer than updating every expert on a small dataset.

Earlier MoE systems could silently drop tokens when an expert queue exceeded capacity, making outputs depend on other users or examples in the batch. Modern infrastructure has reduced these failure modes, but capacity management and communication remain central engineering concerns.

### Upcycling

Upcycling initializes an MoE from an existing dense model: copy the dense MLP into multiple experts, initialize a router, and continue training. Different routing decisions then cause the copies to specialize. This can provide a useful improvement over continued dense training and was validated in several earlier models. It is less common now because, if a large MoE training run is planned, training the MoE from the beginning is often more attractive than first training a dense model and converting it.

## 9. DeepSeek design progression

The DeepSeek models illustrate how architecture and systems design co-evolve:

- **DeepSeekMoE v1:** shared and fine-grained experts, standard TopK routing, and auxiliary balancing losses.
- **v2:** scales the design and adds device-aware communication balancing.
- **v3:** reduces auxiliary-loss dependence with bias-based balancing and uses a sigmoid-plus-softmax weighting variant.

DeepSeek v3 also includes several orthogonal efficiency ideas:

- **Multi-head latent attention (MLA):** project hidden states into a lower-dimensional latent representation and derive Q/K/V from it. Cache the latent representation rather than all keys and values, reducing KV-cache memory. RoPE requires care because positional dimensions and latent dimensions must be handled compatibly.
- **Multi-token prediction (MTP):** predict several future tokens during training. Besides a possible statistical benefit, this can provide a built-in source of speculative decoding proposals during inference.

The overall lesson is that modern architectures are collections of interacting, battle-tested compromises. MoEs exploit sparsity to obtain more parameters for a given active compute budget; efficient attention and latent caching reduce context and serving costs; balancing and communication objectives make the theoretical design usable on real hardware.
