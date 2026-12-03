# 9. Scaling Laws

Scaling laws are empirical rules for predicting how model performance changes with resources such as data, parameters, and training compute. Their engineering purpose is to make expensive training decisions using smaller experiments. Train several small models under a consistent recipe, fit a relationship between resources and loss, and extrapolate to the intended large run. The result is useful only if the measured regime and the large run are sufficiently comparable.

## 1. Background and the basic power law

The idea predates large language models. Generalization theory studies how error changes with sample size, although its bounds are not themselves precise forecasts for a particular neural model. Empirical work by Cortes and Vapnik in the 1990s fitted classifier error as a function of training-set size to avoid an expensive full-data run. Later NLP studies by Banko and Brill and by Kolachina and colleagues examined gains from more data. Hestness and colleagues (2017) found broadly similar power-law trends across speech recognition, translation, and language modeling. They also anticipated the importance of compute and systems speed: faster training can be converted into better accuracy at a fixed time or budget.

The lecture's most common plot puts a resource on the horizontal log axis and loss on the vertical log axis. A straight line suggests a power law. For example, if excess loss follows

\[
L(D)-L_\infty \approx A D^{-\alpha},
\]

where `D` is the amount of data and `L_∞` is an irreducible floor, then `log(L(D) - L_∞) ≈ log A - α log D`. Its slope is `-α`. When the floor matters, plotting `log L` without subtracting it will eventually bend away from a straight line. The clean power-law regime is therefore generally away from the asymptote.

Power laws are **fitted observations**, not a universal theorem for neural networks. Theory and limiting cases can suggest functional forms, but the empirical fit must establish whether one works in a particular setting. The speaker also notes that a narrow span of the horizontal axis can make different functions look nearly linear. Extrapolation is much more credible when the observations cover a wide range of scale.

## 2. Data scaling: what the exponent means

In a simple data-scaling experiment, fix a sufficiently capable model and training procedure, increase the amount of training data, and measure held-out loss. With appropriate hyperparameters, more data should generally lower error until the model or irreducible task error becomes limiting. If a small model has already extracted what its model class can represent, additional data will give a plateau; a pure power law is then the wrong fit unless it includes an asymptote.

Classical estimation gives intuition for polynomial rates. For independent Gaussian observations with variance `σ²`, the sample mean has expected squared estimation error `σ²/n`. Its log-log slope with respect to sample count `n` is `-1`. A more flexible function-estimation problem can converge much more slowly; dimensionality and smoothness affect the rate. The lecture uses a rough nonparametric example with a rate on the order of `n^{-1/d}` to illustrate how a slope near `-0.1` can arise. This is an analogy, not evidence that a language model is literally a ten-dimensional smoother.

Measured neural data-scaling exponents discussed in the lecture are roughly `0.1` to `0.3` in magnitude, much smaller than the sample-mean exponent. Such a slope means improvement continues predictably but slowly: reducing the remaining error substantially requires a large multiplicative increase in data. Different tasks, metrics, and fitted regimes can yield different exponents.

## 3. Data mixtures, repetition, and filtering

A plain data-scaling curve predicts how fast learning improves, but training also requires choosing *which* data to use. Consider news and Wikipedia as two sources. One can train small models over a sweep of mixtures and data amounts, then estimate which mixture will yield the lowest loss at the target scale. In a simple statistical model, mixture choice can change the scaling-law intercept while leaving its slope approximately unchanged. If that also holds empirically, the best mixture at small scale remains best at larger scale. The lecture cautions that mixture experiments are noisy; a large empirical study found that directly selecting the best mixture in small models could work well without an elaborate scaling-law fit.

Reusing a fixed dataset is different from adding fresh data. In a study of data-constrained language models, roughly four passes over data caused little degradation under the studied training recipe, but further repetition fell increasingly behind the extrapolation from fresh-data scaling. A modified law can model the repetition penalty. With unlimited compute and fixed data, repeated epochs and larger models have diminishing returns; other interventions such as regularization or ensembling may help, often changing the intercept more than the slope. These are findings for the studied regimes, not a universal safe epoch count.

The best filtering threshold also depends on scale. When compute is scarce, aggressive filtering can prioritize the highest-quality examples. At greater compute, that narrow pool may need too much repetition, so including more lower-ranked but fresh data can be better. Data curation therefore belongs in the scaling experiment; a filter selected at one compute budget need not remain optimal at another.

## 4. Scaling architecture and optimization choices

The same experimental method can compare architectures: train each candidate at several small compute budgets, plot loss against compute, and compare the curves. A lower intercept means a candidate is better at observed scales; a better slope suggests its advantage may grow. A favorable small-model result alone is insufficient if curves cross or slopes differ. The lecture uses Transformer versus LSTM comparisons and T5 architecture studies as examples. Some interventions, such as gated linear units and sparse expert models, showed useful scaling trends; others did not.

Optimizer comparisons can exhibit similar slopes but different intercepts. Hestness's SGD-versus-Adam example suggests that a major change to training can shift efficiency without changing the rate at which loss improves with more data. This repeated observation is useful, but should not be assumed for a new intervention without measuring it.

Architecture ratios deserve separate attention. The absolute number of layers should generally grow with model size, whereas a ratio of depth to width may have a more stable optimum across scales. Sweeping such ratios at several model sizes tests whether holding them fixed during scale-up is justified. Kaplan and colleagues studied depth, width, attention dimensions, and related choices in this manner.

The horizontal axis must represent the resource that actually matters. Kaplan's reported parameter trends changed depending on whether embedding parameters were counted. In mixture-of-experts (MoE) models, **total parameters** and **active parameters per token** are different quantities. Increasing total expert capacity at the same active compute can improve loss, so inactive-on-a-given-token parameters still matter. Scaling studies can vary sparsity and active parameters at fixed compute to find a useful trade-off. Parameter-count conventions must be explicit when fitting or comparing such laws.

## 5. Critical batch size and learning rate

Large batches permit more data parallelism, but eventually processing more examples in one optimizer step yields diminishing returns. Below the **critical batch size**, reducing gradient noise is highly valuable. Above it, better gradient estimates help less because the local update direction and the need for sequential steps become limiting factors. The critical batch is a practical crossover point, rather than a sharp universal boundary.

One way to estimate it is to choose a target loss, sweep batch sizes, and record both optimizer steps and examples processed to reach that loss. These quantities trade off: fewer steps generally require more examples. A fitted relationship estimates a minimum achievable step count `S_min` and a minimum achievable example count `E_min`; their ratio `E_min / S_min` gives the critical batch in this treatment. A related approximation uses gradient covariance relative to squared gradient norm. The optimum depends on the target loss: as training reaches lower losses, the critical batch tends to rise in a predictable, approximately power-law manner. This supports larger parallel batches later in training or for more demanding runs.

Learning rate must be tuned alongside batch size. Under ordinary width scaling, the best learning rate can decrease as width increases; the lecture gives inverse-width scaling as a rough rule of thumb, not a universal prescription. An alternative is to change parameter initialization and per-component optimizer scaling so the learning-rate optimum transfers more consistently across widths, as in μP. One can either measure and extrapolate the shift in the optimum or design a parameterization intended to keep it stable. The lecture defers detailed comparison to its advanced scaling discussion.

## 6. Predictable pretraining loss does not guarantee downstream quality

Pretraining loss and perplexity are often smooth, low-variance metrics that scale cleanly. A model with better perplexity need not be the best on every downstream task or after post-training. The lecture gives a T5 architecture comparison in which the model favored by the upstream trend was not the strongest downstream model. Consequently, use clean loss curves to establish scaling regularity, then separately check whether the gain transfers to the capabilities that matter.

Individual points in large pretraining scaling plots are often single runs because large evaluation sets and abundant data can make measured loss relatively stable. Hyperparameter and critical-batch experiments may be much noisier. Train and validation losses can be close in a one-pass data regime, but that near-equivalence is less dependable when data are repeated heavily. Held-out evaluation remains the clearer scientific measurement.

## 7. Joint scaling and compute-optimal allocation

At a fixed training compute budget, choosing a larger model leaves fewer tokens to train it on, and vice versa. A rough dense-Transformer cost model is `C ∝ N D`, where `N` is parameter count and `D` is training tokens. Joint scaling laws model loss as a function of both. A simple illustrative form is

\[
L(N,D) \approx L_\infty + A N^{-\alpha} + B D^{-\beta}.
\]

With effectively unlimited data, the data term vanishes and model size limits loss; with an effectively unlimited model, the data term vanishes. Fitting the joint surface on smaller runs and minimizing predicted loss subject to the compute constraint yields a proposed allocation of parameters and tokens. The fit can predict larger-run loss well, but its optimum can be sensitive to experimental and fitting details.

Kaplan et al.'s allocation favored model size growing faster than data with compute, roughly `N ∝ C^0.73` and `D ∝ C^0.27` in the lecture's summary. This encouraged very large, comparatively undertrained models. Hoffmann et al.'s **Chinchilla** study instead found approximately equal exponents for `N` and `D`: as compute increases, model size and tokens should grow together. Its familiar approximate ratio is **20 training tokens per parameter** for the studied training-compute optimum.

Chinchilla checked the allocation in three ways:

1. **Lower envelope:** among many training curves, identify the lowest loss reached at each compute budget, then examine which model size produced those points.
2. **IsoFLOP sweeps:** fix each of several compute budgets, vary the model-size/token trade-off within each budget, find the loss-minimizing size, then fit how those optima move with compute.
3. **Joint surface fit:** fit a proposed `L(N,D)` function to all measured runs and optimize that fitted function under the compute constraint.

The first two methods gave near-equal parameter and token exponents. The originally published third fit differed modestly, with an asymptotically meaningful implication because unequal exponents make the token-to-parameter ratio drift with scale. A later re-fit of data digitized from the published plots found a better fit that aligned more closely with the first two methods. The lesson is to inspect residuals and consistency across fitting methods rather than treating a fitted coefficient as exact.

## 8. Why scaling prescriptions disagree

The Kaplan–Chinchilla difference illustrates how a scaling law reflects its **training recipe and measurement conventions**. A later study reproduced a Kaplan-like result under similar settings, then moved toward the Chinchilla allocation by changing parameter accounting, learning-rate warmup, and optimizer or batch-size settings. Counting or omitting output-layer parameters has a large effect for small models. Warmup that lasts too long relative to a small run can prevent it from reaching its best loss; a fixed large batch can likewise disadvantage smaller models.

Another analysis used the fitted Chinchilla curves to show how studying a much smaller compute regime and excluding parts of the parameter count can make the inferred allocation differ. These explanations emphasize different mechanisms, but both warn that small decisions in the experimental setup can create a large shift in an extrapolated optimum. A scaling law forecasts the continuation of a particular recipe; tune the small runs as carefully as possible and keep them representative of the intended large run.

The Chinchilla ratio optimizes **training compute**, not necessarily production cost. If serving the model many times is expensive, training a smaller model on more tokens can be preferable even when it exceeds the training-compute-optimal token ratio. This is often called "overtraining" relative to Chinchilla, though it may be the correct allocation for the full train-and-serve workload. MoE design similarly introduces active-compute and serving trade-offs beyond a dense-model `N D` calculation.

**Practical procedure:** choose the real objective and resource constraint; train well-tuned small runs across a broad scale range; prefer low-variance evaluation metrics; run IsoFLOP sweeps for competing allocations; check parameter-count and compute conventions; validate the fit and its downstream transfer; then extrapolate to the large run with the recipe held consistent.
