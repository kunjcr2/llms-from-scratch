# 11. Scaling in Practice

Scaling experiments inform more than the allocation of compute between model size and data. They also guide learning rates, batch sizes, optimizers, and architectural choices. This lecture contrasts two ways to manage hyperparameters as models grow: **fit how the optimum changes with scale**, or **change the parameterization so that the optimum transfers more reliably**. Both approaches require validation: a convincing small-scale trend can still fail at larger scale.

See also [Scaling Laws](09_scalaling_laws.md) for compute-optimal training and critical batch size, and [Muon](../../docs/optimization/08_muon_optimizer.md) for more optimizer detail.

## 1. MiniCPM: parameterization and reusable training runs

MiniCPM used a ladder of smaller models to choose settings for a larger target model. Its experiments investigated learning rate, batch size, and the data-to-parameter ratio. Rather than independently tuning the learning rate at every width, the authors used a variant of **maximal update parameterization** (μP), modifying initialization, layer and embedding scales, and per-parameter learning rates. In their experiments the best base learning rate remained approximately constant across model sizes. This does not imply that the same numerical learning rate works for every architecture or parameterization.

Batch size still requires attention. MiniCPM measured training runs at different batch sizes and fitted the compute or data required to reach a target loss. The resulting optimal batch size follows a systematic trend with loss: lower target loss tends to favor larger batches. This resembles the critical-batch analysis from Lecture 9, but a practical optimum depends on the objective and constraints of the experiment.

### Warmup–stable–decay schedules

A cosine learning-rate schedule depends on its intended end time. A run scheduled to end after four million sequences does not have the same earlier learning rates as a run scheduled for eight million, so its final checkpoint is not an equivalent starting point for the longer run.

Warmup–stable–decay (WSD) addresses this with three phases:

1. **Warmup:** increase the learning rate over an initial number of steps, typically independent of the final horizon.
2. **Stable:** maintain a constant learning rate for most of training.
3. **Decay:** reduce the rate near the chosen endpoint, often over roughly 10–20% of the run.

Save checkpoints during the stable phase. To evaluate a different data budget, branch from an appropriate stable checkpoint and run a new decay; to extend training, continue the stable phase and decay later. One long stable run can thus support many data-budget experiments, though each branch still incurs its own decay cost. The decay endpoint can vary by recipe; it is not necessarily zero.

The stable-phase loss can look worse than a cosine run until decay recovers much of the difference. WSD can match or sometimes exceed a tuned cosine schedule, but the speaker notes that cosine may be slightly better in some settings. The practical benefit is flexibility, not a guarantee of superior final loss.

## 2. DeepSeek and scaling recipes

The original DeepSeek LLM study took the complementary approach: sweep learning rate and batch size at several model and compute scales, identify low-loss settings, and fit trends to extrapolate to larger runs. In the lecture's examples, optimal batch size increases and optimal learning rate decreases with training compute. Grid resolution matters: a coarse grid can produce a noisy or misleading fitted optimum, especially for learning rate.

DeepSeek also used WSD-style schedules for an IsoFLOP study. At each fixed compute budget, vary model size and training tokens, compare final losses, and identify the best allocation. Their small-model fits predicted the losses of larger released models reasonably well. MiniCPM likewise fitted scaling laws, but the lecturer cautions that its fitted exponents and claim for a much larger data ratio than Chinchilla are not conclusive.

Other examples show what teams use these tools for:

- **Qwen:** scaling experiments for learning rates and batch sizes, including MoE models.
- **Kimi K2 and Hunyuan:** examine the effect of MoE sparsity or active parameters on loss and compute. Additional sparsity may help at fixed FLOPs, but returns diminish and system costs matter.
- **Llama 3:** relate benchmark answer log loss to downstream accuracy with an approximate sigmoid. Deviations from the fitted curve mean it should not be treated as a universal mapping.
- **MiniMax-01:** compare the scaling of linear, softmax, and hybrid attention to help choose an architecture; the reported curves were broadly comparable in the studied regime.

These are empirical comparisons under particular recipes, not universal architecture rankings. Integrating pretraining scaling with the effects of post-training remains an open problem in the lecture.

## 3. Hyperparameter scaling is conditional

The StepFun study described in the lecture grids learning rate and batch size across model and data sizes. At fixed model and data budgets, its loss surface has relatively smooth slices, making the optimum more tractable to estimate. In its experiments:

- Optimal batch size follows the amount of training data fairly consistently across the examined model sizes, roughly like a square-root trend in the fitted regime.
- Optimal learning rate decreases with model size and increases with data size. The lecturer stresses that the latter dependence is disputed by other work.
- Some trends transfer approximately to MoEs when active model size is accounted for, while changing the data distribution can shift the optima.

These results do not contradict every compute-based fit: along a compute-optimal trajectory, model size and data both change with compute. The net trend depends on their fitted exponents. Different studies also use different independent variables and training recipes.

Use a published law as a starting point when its regime resembles yours. For a costly run, validate it on your own data, architecture, optimizer, schedule, and weight decay. Jointly sweep the sensitive parameters when possible; learning rate and batch size interact with each other and with other hyperparameters. Full grids become expensive quickly, so practical studies often prioritize these two and then sweep other settings locally.

## 4. Comparing optimizers across scale

An optimizer can look excellent on a small benchmark yet show a smaller advantage in large runs. A fair comparison tunes each optimizer's learning rate and other relevant settings, including weight decay. A poorly tuned baseline can make an improvement disappear once the baseline is properly tuned.

Two scaling axes deserve separate tests:

1. **Overall compute:** compare performance across increasing model and data budgets, preferably holding the model–data relationship fixed.
2. **Token-to-parameter ratio:** vary how much data is processed per parameter. An algorithm that works well in an overparameterized, data-limited regime may behave differently when the model sees much more data per parameter.

In one optimizer study discussed in the lecture, Muon's relative speedup over Adam diminished with increasing scale, while its relative gains were fairly consistent across the token-to-parameter ratios tested. Neither finding establishes a universal rule. The Marin example reinforces the risk: an apparently clean scaling trend eventually deteriorated and training became unstable. Parameterization and optimizer changes improved subsequent runs. Extrapolation requires checking stability as well as fitting loss.

### Muon

Ordinary momentum accumulates a gradient update and applies it to the weights. Muon treats matrix-valued weights specially: it approximately orthogonalizes the momentum update before applying it. If an update matrix has singular value decomposition `B = U Σ Vᵀ`, the idealized operation replaces its nonzero singular values with ones, producing a polar-factor update `U Vᵀ` in the full-rank case. This changes the scale of update directions in matrix space, rather than normalizing individual coordinates as Adam approximately does.

Practical Muon uses a finite Newton–Schulz iteration based on matrix multiplications, not an explicit SVD, so this is an approximate spectral transformation. Vector parameters and other unsuitable tensors commonly use a different optimizer such as AdamW. Layer shape and update scaling also matter in an implementation.

Kimi K2 demonstrated that a Muon-based recipe can train a large model, with additional measures for stability. The lecture notes that the release did not provide a controlled Adam comparison at that scale. Successful training therefore establishes feasibility, not that Muon is necessarily better than AdamW at frontier scale.

## 5. μP: keeping learning dynamics comparable

The goal of μP is to make hyperparameters, especially a base learning rate, more transferable as width changes. It achieves this through coordinated choices of initialization, parameter scaling, and learning-rate multipliers. Residual scaling and special treatment of embeddings, output heads, and other parameter types may also be needed. These choices are a coupled recipe: copying one rule alone does not reproduce a complete μP implementation.

The lecture motivates the rules through two desired properties as width grows:

1. Individual activations at initialization stay order one rather than exploding or vanishing.
2. A training step can produce an order-one change in features, so feature learning does not disappear in the wide limit.

If a width-`n` activation vector has order-one coordinates, its norm is typically of order `√n`. The same norm scaling is desired for an order-one per-coordinate change. In the lecture's simplified deep linear network, consider a layer `hₗ = Wₗ hₗ₋₁`. After an update,

```text
Δhₗ = Wₗ Δhₗ₋₁ + ΔWₗ hₗ₋₁ + ΔWₗ Δhₗ₋₁.
```

Keeping these terms at the desired scale motivates an update operator norm on the order of `√(fan-out / fan-in)`. For a single-example SGD update, the weight gradient is an outer product. With further assumptions, including order-one loss change and no destructive cancellation, the lecture sketches an SGD learning-rate scaling proportional to `fan-out / fan-in`; its corresponding Adam argument gives a dependence proportional to `1 / fan-in`. These are illustrative scaling results for the stated setup, not a drop-in universal recipe. Exact multipliers depend on the parameterization, optimizer, tensor role, and conventions.

The reasoning is dimensional rather than a general proof: choose desired invariants, make assumptions about activation and gradient magnitudes, and derive scaling constraints. It explains why different layers can need different initialization and learning-rate rules.

### Evidence and limits

MiniCPM and Cerebras examples suggest that μP variants can stabilize learning-rate transfer and improve scaling predictions. A stress test discussed in the lecture found good transfer under controlled width scaling, including for several practical variations. It also found failures in some tested configurations with learned RMSNorm gain, sign-based optimizers, or large decoupled weight decay. These are empirical findings for those setups, not claims that such components always invalidate every μP variant.

μP is a tool for reducing hyperparameter drift, not a substitute for testing. Fitted hyperparameter scaling laws are another useful tool. In either case, measure across enough scales, keep the target recipe comparable, and check whether the predicted trend and training stability survive at larger scale.
