# World Models From Scratch - Lecture 13

## LeWorldModel: A Small JEPA Trained from Pixels

Lecture 13 introduces **LeWorldModel (LeWM)**: a compact, action-conditioned JEPA trained end-to-end on interaction data. The transcript's “low/love world model” refers to LeWM, and “cigar loss” refers to **SIGReg**.

## 1. Motivation: Compact Task-Specific Representations

The lecture contrasts LeWM with DINO-WM's frozen, pretrained visual features. Its guiding question is whether a small encoder trained for a particular environment can retain the information needed for planning at lower computational cost.

In the configuration discussed, DINO-WM uses an approximately 86M-parameter encoder and 196 patch tokens per observation. LeWM instead passes one summary embedding per frame to its predictor. Token count matters during imagined rollouts, where a planner evaluates many candidate action sequences; encoder cost also matters when processing actual observations. The encoder need not be rerun for every imagined latent state.

The [LeWM paper](https://arxiv.org/abs/2603.19312) reports approximately 15M parameters, training on one GPU in a few hours, and planning up to 48 times faster than foundation-model-based baselines. These are experimental results under particular settings, rather than a universal speed or accuracy guarantee.

## 2. Encoder and Predictor

The lecture describes:

| Component | Configuration |
| --- | --- |
| Encoder | ViT-Tiny, about 5M parameters |
| Encoder depth and width | 12 layers, 3 attention heads, hidden dimension 192 |
| Frame representation | Final CLS embedding, followed by a projection |
| Predictor | About 10M parameters; 6 Transformer layers, 16 attention heads |
| Action conditioning | Adaptive layer normalization |

The encoder still processes image patches internally. “One token per frame” describes the representation supplied to the dynamics predictor; it does not mean the vision Transformer has no patch tokens. Through self-attention, the CLS token aggregates information across the image.

For observation $o_t$ and action $a_t$, the basic computation is

$$
z_t=f_\theta(o_t), \qquad
\hat z_{t+1}=g_\phi(z_{t-H+1:t},a_{t-H+1:t}).
$$

Both encoder and predictor learn from scratch. The target embedding is produced by the same trainable encoder.

## 3. Why Prediction Alone Can Collapse

A schematic prediction objective is

$$
\mathcal L_{\mathrm{pred}}
=\mathbb E\left[\|\hat z_{t+1}-f_\theta(o_{t+1})\|_2^2\right].
$$

If the encoder maps every observation to the same constant, the predictor can output that constant and obtain a small prediction loss without learning useful dynamics. Prediction accuracy alone therefore does not establish representation quality.

## 4. SIGReg Prevents the Trivial Solution

**Sketched-Isotropic-Gaussian Regularization (SIGReg)** encourages embedding diversity by matching random one-dimensional projections to a Gaussian target. For random unit direction $u_m$, a projection is $h_m=Zu_m$. A distribution-matching statistic is averaged across directions.

The training objective combines prediction and regularization:

$$
\mathcal L=\mathcal L_{\mathrm{pred}}+\lambda\,\operatorname{SIGReg}(Z).
$$

This lets LeWM train without an EMA target encoder or stop-gradient. The [paper's method section](https://arxiv.org/html/2603.19312v1) explains the projection test and joint optimization.

The transcript's claim about “a few dimensions” needs qualification: matching all one-dimensional projections characterizes a joint distribution; finitely many sampled directions provide a practical approximation. Gaussian regularization discourages collapse but does not by itself guarantee semantic usefulness, perfect dynamics, or successful control.

## 5. Goal Reaching with MPC

Control follows the DINO-WM pattern:

1. Encode the current image and goal image.
2. Sample candidate action sequences.
3. Predict each sequence's latent rollout.
4. Score its distance to the goal embedding.
5. Execute a short part of the best plan and repeat with a fresh observation.

LeWM learns representations and dynamics rather than directly outputting a policy's actions. Training in the lecture is environment-specific; the compact architecture alone does not establish generalization across robots or unrelated tasks.

## 6. Suggested Projects

The lecturer proposes reproducing PushT, then adapting the method to an SO-101 cube-picking task using recorded observations and actions. Picking can precede pick-and-place. Another proposed extension is to train one shared model across four tasks and compare it with separate models.

These are project suggestions, not demonstrated results in these notes. Useful evaluation separates prediction loss, planning success, latency, and generalization to held-out starts and goals.
