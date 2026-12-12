# Mixture of Experts and Looped Transformers

Notes from the supplied workshop transcript, organized around two choices: which experts process a token, and how often shared layers process its representation. Model-specific figures refer to Inkling 2 Mini as discussed in the workshop.

Related: [MoE fundamentals](../../foundations/architectures/mixture_of_experts.md), [DeepSeek MoE](../deepseek/notes/mixture_of_experts.md), and [recurrent depth](recurrent_depth_loop_transformers.md).

## 1. Experts and a Gating Network

The historical starting point is Jacobs, Jordan, Nowlan, and Hinton's [Adaptive Mixtures of Local Experts (1991)](https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf). An expert is a learned network, not a predefined subject specialist. A gating network receives the input and learns how to combine expert outputs.

For representation $x$, expert outputs $E_i(x)$, and router logits $r_i(x)$:

$$
g_i(x)=\frac{\exp r_i(x)}{\sum_j\exp r_j(x)},
\qquad y(x)=\sum_i g_i(x)E_i(x).
$$

In the lecture's scalar example, expert outputs are $[0.9,0.4,0.5,0.1]$ and logits are $[3,2,1,0]$. Softmax gives approximately $[0.6439,0.2369,0.0871,0.0321]$, producing $y\approx0.7211$. The transcript's $0.736$ does not match those inputs. Independent sigmoid scores also do not generally sum to one; normalization must be explicit if a convex mixture is intended.

## 2. Cooperation versus Specialization

With squared error on the combined answer,

$$
L=\left(y^*-\sum_i g_iE_i\right)^2,
\qquad
\frac{\partial L}{\partial E_i}=2g_i(y-y^*).
$$

Experts share the overall prediction error. The lecture contrasts this with weighting individual expert errors, schematically $\sum_i g_i(y^*-E_i)^2$, where each expert learns from its own answer.

The original work also develops a probabilistic mixture objective. A simplified fixed-variance Gaussian form is

$$
L_{\mathrm{mixture}}=-\log\sum_i g_i(x)
\exp\left(-\frac{\|y^*-E_i(x)\|^2}{2\sigma^2}\right)
+\text{constant}.
$$

This encourages responsibility for examples an expert explains well. It should not be reduced to a claim that all MoEs train on separate expert MSEs. Modern language-model MoEs generally learn through the language-model loss, with routing objectives or balancing mechanisms as needed.

The lecturer's hospital analogy captures the intuition: a gate learns whose opinion to favor, and experts become useful for different inputs. Specialization need not correspond to human-readable categories.

## 3. Sparse Routing and Conditional Computation

A dense mixture evaluates every expert. Sparse routing selects a small subset $S(x)$ before evaluating expert networks:

$$
S(x)=\operatorname{TopK}(r(x),k),\qquad
y(x)=\sum_{i\in S(x)}\tilde g_i(x)E_i(x).
$$

Weighting and renormalization depend on the implementation. Routing uses contextual hidden representations, so “cat” can select different experts in different contexts and layers.

The [2017 sparsely gated MoE paper](https://arxiv.org/abs/1701.06538) placed expert layers in an LSTM-based model. It used noisy top-$k$ gating and balancing losses to make large expert pools practical. Noise promotes exploration; it does not guarantee balanced utilization by itself.

The workshop's example expert has matrices of sizes $512\times1024$ and $1024\times512$, totaling $1{,}048{,}576$ weights without biases. Activating four experts from a huge pool illustrates how total capacity can grow while expert arithmetic per token stays approximately fixed. Routing, dispatch, communication, and hardware utilization still affect runtime.

## 4. Where Experts Sit in a Transformer

Most familiar MoE Transformers replace selected token-wise feed-forward blocks with expert networks while keeping attention shared. Attention mixes information across sequence positions; an FFN transforms each contextual token independently.

```text
hidden states -> shared attention -> router -> selected experts
                                                   |
                              next block <- weighted outputs
```

Residual connections and normalization are omitted. Each MoE layer has its own expert bank and routing decision. Some models retain dense layers, so routing need not occur in every layer.

Expertizing attention is possible but needs additional design for queries, keys, values, and communication. It is not mathematically impossible merely because tokens route differently. Nor does every expert necessarily occupy its own GPU.

| Model | Routing emphasized in the workshop | Contribution |
| --- | --- | --- |
| [GShard (2020)](https://arxiv.org/abs/2006.16668) | Top-2 | Large multilingual MoE Transformers and automatic sharding |
| [Switch Transformer (2021)](https://arxiv.org/abs/2101.03961) | Top-1 | Simpler routing and trillion-parameter scale |

Reported quality and training-cost gains depend on the baseline and benchmark. More stored parameters do not imply proportionally more per-token FLOPs, but sparse routing does not automatically improve wall-clock efficiency.

## 5. Inside an Expert: Three Matrices

A common gated FFN, such as SwiGLU, computes

$$
E(x)=W_{\mathrm{down}}\left[
\operatorname{SiLU}(W_{\mathrm{gate}}x)\odot(W_{\mathrm{up}}x)
\right].
$$

For model width $d$ and expert intermediate width $m$, this uses approximately $3dm$ parameters without biases. The internal gate modulates features; the router selects whole experts. They are separate mechanisms. A SwiGLU gate is not a probability constrained to $[0,1]$.

## 6. Inkling 2 Mini: Counting Stored Weights

Using the workshop's dimensions, $d=2304$ and $m=1152$:

$$
P_{\mathrm{expert}}=3\times2304\times1152
=7{,}962{,}624\approx7.96\text{M}.
$$

With 128 experts per layer and 24 layers:

$$
P_{\mathrm{experts}}=24\times128\times7{,}962{,}624
=24{,}461{,}180{,}928\approx24.46\text{B}.
$$

That is approximately 92.7% of the cited 26.4B total. Other components account for the remainder; this calculation does not reconstruct the whole checkpoint. See the [official model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini).

## 7. Looping: Reuse Layers for More Computation

The workshop describes four six-layer blocks. Blocks 2 and 3 run three times, while the first and last run once:

```text
input -> block 1 -> [block 2 -> block 3] x 3 -> block 4 -> output
          6                 12 x 3                6
```

This gives $6+3(12)+6=48$ layer applications from 24 stored layers. Repeated blocks share parameters, while hidden states differ across passes. The model loops intermediate representations rather than re-tokenizing the prompt.

The [official release](https://thinkingmachines.ai/news/inkling-2-mini/) reports 26.4B total parameters, 3.4B active, and 5.4B weight activations per token after counting loops. The last figure counts repeated uses, not new stored weights.

The workshop estimates each layer application as

$$
18.9\text{M attention weights}+8(7.962624\text{M expert weights})
\approx82.60\text{M}.
$$

Two additional passes through 12 layers therefore add

$$
2\times12\times82.60\text{M}\approx1.98\text{B}
$$

weight uses, explaining the approximately 2B difference. This does not independently derive the 3.4B baseline. Weight-use counts are also a proxy rather than an exact FLOP or bandwidth measurement.

## 8. Reasoning Intuition and Its Limits

The lecture's example links three facts: the cat's owner is Asha; Asha's teacher is Bala; Bala lives in Pune. Repeated computation can refine representations while resolving linked facts.

This is an intuition, not a rule that one layer equals one reasoning step. A 24-layer model has no universal limit of 24 logical steps. Multiple heads, learned representations, and generated tokens make the relationship more complicated.

Generating another token supplies another forward computation conditioned on earlier text, usually using cached keys and values for prior positions. Looping supplies more internal computation before emitting the next token. Both mechanisms can coexist, and a looped model can still generate chain-of-thought text.

More experts increase conditional capacity; recurrent passes increase sequential computation. Both can improve reasoning, but address different architectural constraints. Layer reuse has a long history, including [Universal Transformers (2018)](https://arxiv.org/abs/1807.03819).

## 9. Depthwise Attention

A simplified residual stack follows

$$
h_\ell=h_{\ell-1}+F_\ell(h_{\ell-1}),\qquad
h_L=h_0+\sum_{\ell=1}^L F_\ell(h_{\ell-1}).
$$

This expansion does not mean updates have equal magnitude or inherently “pollute” the representation: each update is learned and depends on earlier computation.

The workshop describes attention residuals that maintain block summaries $v_b$ and learn which to read. A schematic depthwise mixture is

$$
\alpha_{\ell b}=\operatorname{softmax}_{b\in A_\ell}
\big(s(q_\ell,v_b)\big),\qquad
x_\ell=\sum_{b\in A_\ell}\alpha_{\ell b}v_b.
$$

$A_\ell$ contains only available summaries. Before layer 15 in a first pass, blocks 1 and 2 are complete, block 3 is partial, and block 4 is unavailable. The initial embedding can also be a source.

This mixes information across depth for a token; ordinary self-attention mixes sequence positions. These equations explain the concept rather than specify exact code. A dot product equals cosine similarity only with appropriate normalization. A zero logit generally receives positive softmax weight rather than being ignored entirely.

## 10. Cross-Loop Attention

Depthwise attention selects summaries from current computation. Cross-loop attention additionally reads completed middle-block summaries from the previous pass. For pass $p>1$, a schematic message and gated combination are

$$
m_\ell^{(p)}=\sum_{b\in\{2,3\}}\beta_{\ell b}^{(p)}v_b^{(p-1)},
$$

$$
\tilde x_\ell^{(p)}=
g_{\mathrm{keep}}\odot x_\ell^{(p)}
+g_{\mathrm{gain}}\odot m_\ell^{(p)}.
$$

The workshop describes initializing the message contribution to zero and learning to use it during training. Each pass starts from the prelude, builds current-pass summaries, and can consult the prior pass's message.

A reused layer 13 in pass 2 can read a summary containing work from layer 18 in pass 1. That computation has already completed; it does not violate causal ordering. Information arrives through summaries rather than necessarily exposing individual layer outputs.

## 11. Storage, Execution, and Monitoring

| Mechanism | Main choice | Trade-off |
| --- | --- | --- |
| Sparse MoE | Which experts process a token? | Store many experts; execute a subset |
| Looping | How often are shared layers applied? | Reuse weights; execute additional passes |
| Generated reasoning | How much intermediate text is produced? | Add sequence positions and forward computations |

In the workshop's stored-weights versus weight-uses plot, more loops move vertically while checkpoint size stays fixed. Physical memory reads also depend on caches, batching, and precision.

Expert pruning and low-bit storage are separate choices from recurrence. Weight sharing does not automatically share KV-cache states across passes, because activations differ.

Extra latent computation may reduce what can be inferred from written reasoning, but chain-of-thought text is not a complete or guaranteed faithful record of internal computation in either architecture. The workshop's rankings, broad claims about undisclosed frontier models, and “80 years old” description are not treated here as established architectural facts.
