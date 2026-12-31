# 16. Post-Training: RL with Verifiable Rewards

Reinforcement learning with verifiable rewards (RLVR) trains a language model on feedback from checks such as math answer equivalence or code tests. This lecture builds on [Lecture 15](15_post_training.md), moving from preference-based rewards to reasoning tasks, then comparing the training recipes of DeepSeek, Kimi, and Qwen. [Stanford Lecture 16](https://www.youtube.com/watch?v=dIFAi87Ws4E)

## 1. Why verifiable rewards matter

In RLHF, a reward model trained on finite preference data is a proxy for what people want. As the policy changes, strong optimization can find outputs that earn higher scores without becoming more helpful or accurate. KL regularization can slow drift, but fresh preference data may be needed to correct the proxy. In Go, the win condition supplies a reliable objective even as play improves. Math and coding can offer a similar signal when a checker reliably evaluates the intended task. This makes it possible to keep generating training experience without annotating each rollout.

The choice of feedback determines what can be learned. **Outcome supervision** scores the result, such as the final answer or test suite outcome. **Process supervision** scores intermediate steps and can offer denser feedback, but it requires a rubric or model that can assess those steps at scale. With sparse outcome rewards, the policy still needs enough successful samples to distinguish useful responses from failures.

## 2. Policy gradients and PPO

Let $x$ be a prompt, $y=(y_1,\ldots,y_T)$ a sampled response, and $R(x,y)$ its reward. In the sequence-level view, the prompt is the state and the entire completion is the action. REINFORCE gives the gradient of expected reward.

$$
\nabla_\theta J=\mathbb E_{x,y\sim\pi_\theta}\left[(R(x,y)-b(x))\nabla_\theta\log\pi_\theta(y\mid x)\right],
\qquad \log\pi_\theta(y\mid x)=\sum_t\log\pi_\theta(y_t\mid x,y_{<t}).
$$

This resembles a weighted SFT update. Under gradient ascent, a positive weight raises the sampled response's likelihood and a negative weight lowers it. A prompt-dependent baseline $b(x)$ can reduce variance because $\mathbb E[\nabla_\theta\log\pi_\theta(y\mid x)\mid x]=\nabla_\theta\sum_y\pi_\theta(y\mid x)=0$. Hold the baseline fixed in the policy update.

**Proximal Policy Optimization (PPO)** makes rollout reuse possible. Collect a batch with $\pi_{\mathrm{old}}$, estimate token advantages $\hat A_t$, then take several optimizer steps on the batch. For prefix $s_t=(x,y_{<t})$, the clipped objective uses

$$
\rho_t=\frac{\pi_\theta(y_t\mid s_t)}{\pi_{\mathrm{old}}(y_t\mid s_t)},
\qquad L_t=\min\!\left(\rho_t\hat A_t,\ \operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\right).
$$

Clipping removes the surrogate's incentive to raise the probability of a positive-advantage action past the upper threshold or lower the probability of a negative-advantage action past the lower threshold. The rollout policy in this ratio is the snapshot that generated the data. The reference policy in a KL penalty serves a separate purpose, anchoring behavior during training.

In LLM PPO, a critic predicts expected return at each token prefix. Generalized advantage estimation (GAE) accumulates value prediction errors with weights $(\gamma\lambda)^k$, where $\gamma$ discounts future rewards and $\lambda$ controls how much the estimate relies on later errors. With $\gamma=\lambda=1$, it reduces to the undiscounted remaining return minus the value baseline. If the reward is purely terminal, every token shares that return before subtracting its own baseline. Token-level KL rewards can still make remaining returns differ across prefixes.

The pseudocode is short, but policy and critic training, the rollout buffer, and high-variance estimates interact. A separate critic can consume memory comparable to the policy. A sampled log-ratio contribution to KL can be negative even though its expectation is nonnegative. Flooring individual samples at zero changes the estimator. DPO gives a simpler route for pairwise preference data, while a task checker naturally gives scalar rewards for sampled responses. [PPO paper](https://arxiv.org/abs/1707.06347)

## 3. GRPO replaces the critic with a group baseline

**Group Relative Policy Optimization (GRPO)** samples $G$ completions for each prompt from the rollout policy and computes a score $r_i$ for each completion. In the outcome-supervised version, every generated token in completion $i$ gets the same group-relative advantage $A_i$.

$$
A_i=\frac{r_i-\bar r}{s_r+\varepsilon},\qquad \bar r=\frac{1}{G}\sum_{j=1}^G r_j.
$$

Here $s_r$ is the within-prompt reward standard deviation. An implementation needs a finite denominator for tied rewards and a defined standard deviation for singleton groups. A group with identical rewards has zero reward advantages. For rewards $[1,1,0,0]$, the population standard deviation is $0.5$ and the advantages are approximately $[1,1,-1,-1]$.

The original GRPO objective averages the PPO clipped term over the tokens in each response and subtracts a reference KL penalty. With the KL term omitted for readability, its reward part is

$$
\frac{1}{G}\sum_{i=1}^G \frac{1}{T_i}\sum_{t=1}^{T_i}
\min\!\left(\rho_{i,t}A_i,\ \operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)A_i\right).
$$

For a fresh on-policy update, $\rho_{i,t}=1$ at the point where the gradient is evaluated, so clipping is inactive. Keep the numerator differentiable and freeze the sampled advantage and the denominator. Substituting a literal `1` before differentiating would erase the policy gradient. The on-policy loss can instead use the advantage-weighted token log probabilities directly, with the chosen reduction and KL penalty. DeepSeekMath reported better results with GRPO than rejection fine-tuning (RFT), which fits only successful sampled answers. It also found gains from process supervision in its setup. [DeepSeekMath](https://arxiv.org/abs/2402.03300)

## 4. The two GRPO normalizations change the update

- **Per-response length.** Dividing by $T_i$ gives each token weight $A_i/T_i$. With equal negative advantages, the penalty per token is ten times smaller in a 1,000-token failure than in a 100-token failure. For positive advantages, per-token reinforcement is stronger in shorter correct completions. Dr. GRPO's controlled comparisons found that incorrect responses accounted for much of the observed growth in response length.
- **Within-prompt reward standard deviation.** For binary rewards with a fraction $p$ of successes, the population standard deviation is $\sqrt{p(1-p)}$. Among groups with mixed outcomes, dividing by this quantity scales the centered gradient more for mostly correct or mostly incorrect groups than for evenly split groups. An all-correct or all-wrong group still contributes zero reward gradient because its centered rewards are zero.

The clean baseline identity applies to subtraction of an action-independent quantity. Even without the two normalizations, the sampled group mean includes the focal response. With $G$ independent completions and fixed group size, this scales the expected unnormalized reward gradient by $(G-1)/G$. A leave-one-out mean is independent of the focal action conditional on the prompt and gives an unbiased baseline. Dr. GRPO removes the reward standard-deviation scaling and uses a constant length divisor in place of the per-response length. [Dr. GRPO](https://arxiv.org/abs/2503.20783)

## 5. DeepSeek-R1 and R1-Zero

**R1-Zero** starts from DeepSeek-V3-Base and runs GRPO without the long-CoT SFT warmup. Its rule-based rewards score correctness and the format of the response, including tags around the chain of thought (CoT). This simple recipe produced strong reasoning scores, but the outputs sometimes mixed languages and were difficult to read. Longer CoTs alone are ambiguous evidence of better reasoning because GRPO can lengthen failed responses. Self-correction language can also appear in base models. [DeepSeek-R1](https://arxiv.org/html/2501.12948v1), [Dr. GRPO](https://arxiv.org/abs/2503.20783)

**R1** uses a four-stage post-training pipeline.

1. Fine-tune on a small set of readable long-CoT examples to initialize the reasoning policy.
2. Run reasoning RL with outcome rewards and a language-consistency reward.
3. Rejection-sample correct traces from the improved policy, mix them with general instruction data, and train a fresh SFT checkpoint.
4. Run general RL with rule-based rewards for reasoning tasks and preference rewards for open-ended tasks.

The report also describes unsatisfactory results with process reward models and Monte Carlo tree search in this recipe. Distilling R1 traces with SFT improved smaller Qwen and Llama models. RL can generate supervision when good solution traces are scarce. Once a strong teacher has produced those traces, imitation can transfer much of the behavior to compatible students. [DeepSeek-R1](https://arxiv.org/html/2501.12948v1)

## 6. Kimi k1.5 and the Lagrange multiplier derivation

Kimi uses a different route to a group-mean baseline. At each mirror-descent iteration, use the current snapshot $q(y)=\pi_{\theta_i}(y\mid x)$ as the reference. Fix one prompt $x$, write $p(y)$ for the new policy over full responses, and abbreviate the reward as $r(y)$. The optimization ranges over distributions on the reference policy's support.

$$
\max_p\;\sum_y p(y)r(y)-\tau\sum_y p(y)\log\frac{p(y)}{q(y)}
\quad\text{subject to}\quad \sum_y p(y)=1,\quad p(y)\ge 0.
$$

**What the multiplier does.** The probabilities share a budget of one, so moving probability to one response requires taking it from another. Introduce a scalar $\lambda$ for the normalization constraint. The KL weight $\tau>0$ is chosen before optimization, while $\lambda$ is solved separately for each prompt. For positive reference probabilities and finite rewards, the solution is interior on that support. The Lagrangian and its stationarity equation are

$$
\begin{aligned}
\mathcal L(p,\lambda)&=\sum_y p(y)r(y)-\tau\sum_y p(y)\log\frac{p(y)}{q(y)}-\lambda\left(\sum_y p(y)-1\right),\\
0&=\frac{\partial \mathcal L}{\partial p(y)}=r(y)-\tau\left(\log\frac{p(y)}{q(y)}+1\right)-\lambda.
\end{aligned}
$$

The $+1$ comes from differentiating $p\log p$. Every response has the same marginal value $\lambda$ at the optimum. Solving the second line gives $p(y)=q(y)e^{r(y)/\tau}e^{-1-\lambda/\tau}$. Summing over responses then sets the common factor to $1/Z(x)$, so

$$
p^*(y)=\frac{q(y)e^{r(y)/\tau}}{Z(x)},\qquad
Z(x)=\sum_y q(y)e^{r(y)/\tau},\qquad \lambda=\tau(\log Z(x)-1).
$$

Exponential reweighting multiplies the reference odds of one response against another by $e^{(r_1-r_2)/\tau}$. Smaller $\tau$ increases the impact of a reward gap. The objective is concave in $p$, so this normalized solution is a global optimum in distribution space.

**From the optimum to a trainable loss.** Taking logs gives $r(y)-\tau\log Z(x)=\tau\log[p^*(y)/q(y)]$. Lecture 15's DPO derivation cancels the prompt constant by taking the difference between two responses. Kimi uses the equality as a regression target for sampled responses. Estimating $\tau\log Z(x)$ with the mean sampled reward $\bar r$ avoids the exponential average. This is motivated by the large-$\tau$ expansion $\tau\log\mathbb E_q[e^{r/\tau}]=\mathbb E_q[r]+O(1/\tau)$ for bounded rewards.

$$
L(\theta)=\frac{1}{G}\sum_i\left[(r_i-\bar r)-\tau\ell_i(\theta)\right]^2,
\qquad \ell_i(\theta)=\log\frac{\pi_\theta(y_i\mid x)}{q(y_i)}.
$$

With rewards and $q$ held fixed, the descent direction is proportional to the average of $[(r_i-\bar r)-\tau\ell_i]\nabla_\theta\log\pi_\theta(y_i\mid x)$. It contains a group-mean-centered policy update and the gradient of a squared log-ratio penalty. The KL term motivated the exact distribution-space solution. The squared regression loss is the practical surrogate, with no reward-standard-deviation or per-response-length divisor. [Kimi k1.5, §2.3.2](https://arxiv.org/html/2501.12599#S2.SS3.SSS2)

## 7. Kimi's data, length control, and verification

- **Difficulty and curriculum.** Use sampled pass rates to estimate difficulty, begin with learnable tasks, and then shift toward harder ones. Kimi tracks success during training and samples proportionally to $1-s_i$, where $s_i$ is the estimated success rate. The separate best-of-eight filter removes general QA prompts a model can answer by guessing without CoT. It targets answer guessability.
- **Length reward.** Kimi rewards shorter correct responses and penalizes unusually long incorrect responses within a group. Incorrect responses get no bonus for being short, leaving room to explore a path that might recover. This makes token economy an explicit reward choice. Chain length matters because each extra generated token costs inference time.
- **Checking outcomes.** Code tasks can use test cases generated from reference solutions. A math equivalence judge can recognize $1/2$ and $0.5$ as the same answer, even if the model uses an unexpected format. A strict parser can reject a valid answer, while a loose checker can accept an invalid one.
- **Comparison with imitation.** Expert iteration repeatedly samples, keeps successful responses, and fine-tunes on them. In Kimi's ablations, including negative updates for below-baseline responses improved over positive-only expert iteration. This is evidence about Kimi's setup, alongside the separate evidence that distilling a stronger teacher can work well. [Kimi k1.5](https://arxiv.org/abs/2501.12599)

## 8. Rollout infrastructure and scaling

RL combines autoregressive inference for rollouts with gradient-based training. In a synchronous batch, one long response can stall an update after shorter responses have finished. Length limits, scheduling, and Kimi's partial rollouts address different aspects of that straggler problem. The trainer and sampler can share accelerators and alternate, or run on separate resources and transfer weights. In either setup the rollout's policy version matters. Reusing old rollouts increases utilization and sample efficiency, but the behavior policy drifts from the policy being optimized. Fresh on-policy rollouts give simpler updates at the cost of more generation. [Kimi k1.5, §2.6](https://arxiv.org/html/2501.12599#S2.SS6)

## 9. Qwen3 and Qwen3-Coder-Next

**Qwen3** combines long-CoT cold-start SFT, reasoning RL, thinking-mode fusion, and general RL. Its reasoning stage uses 3,995 query-verifier pairs chosen to be challenging, still learnable from the cold-start checkpoint, and broad across domains. The cold-start curation also filters prompts answerable without CoT and checks for overlap with validation. Fusion trains the same weights to handle `/think` and `/no_think`. When a thinking budget runs out, a template can end the reasoning block and ask for a final answer using the reasoning so far. Benchmark performance generally improves smoothly with the budget. Fusion and general RL improve instruction following and general tasks, with some loss on specialized math and coding benchmarks. Qwen also distills smaller students from stronger teachers. [Qwen3 report](https://arxiv.org/abs/2505.09388)

**Qwen3-Coder-Next** brings agent data in early. Mid-training uses long repository contexts, pull requests with retrieved context, text mixed with code, agent traces, and fill-in-the-middle examples. Post-training specializes experts for web development, UX and tool formats, single-turn coding QA, and multi-turn software engineering, then distills them into one model. Software-engineering RL needs runnable repository environments and tests that score the resulting changes. The report gives 70.6% on SWE-bench Verified with SWE-Agent for a mixture-of-experts model with 80B total parameters and 3B active per token. This result measures performance with that benchmark and harness. [Qwen3-Coder-Next report](https://arxiv.org/abs/2603.00729)

**A verifier is part of the environment.** In the coding case, exposure to future repository fixes inflated reward by leaking answers. In formal mathematics, a verifier's configuration and trusted inputs determine what a pass certifies. Isolate answer artifacts from rollouts, keep the scoring environment under evaluator control, and investigate sudden reward jumps with held-out evaluation and trajectory inspection. Verifier reliability is what lets more optimization translate into genuine improvement. [Qwen3-Coder-Next report](https://arxiv.org/abs/2603.00729), [Stanford Lecture 16](https://www.youtube.com/watch?v=dIFAi87Ws4E)

The closing discussion ties exploration back to the starting model. Pretraining supplies broad coverage, mid-training can improve domain and long-context coverage, and SFT can make successful rollouts common enough to learn from. The importance of any one stage depends on what the starting model can already sample and how sparse the reward is. [Stanford Lecture 16](https://www.youtube.com/watch?v=dIFAi87Ws4E)
