# World Models From Scratch - Lecture 15

## DreamZero: Joint Video and Action Generation

Lecture 15 explains DreamZero's architecture and flow-matching objective, then describes the lecturer's SO-101 adaptation experiment. The experiment details below are attributed to the supplied transcript.

## 1. From a Video Backbone to a Robot Policy

DreamZero is a **world-action model (WAM)** built around a pretrained video diffusion Transformer. Instead of generating a video and passing it to a separately trained inverse dynamics model, it jointly predicts future video and robot actions.

The original model uses a Wan2.1 image-to-video backbone described as 14B. Visual observations are encoded into video latents; language and proprioceptive state supply additional conditioning. Shared computation connects the video and action outputs. See the [paper](https://arxiv.org/abs/2602.15922) and [official implementation](https://github.com/dreamzero0/dreamzero).

A schematic conditional distribution is

$$
p_\theta(o_{L:L+H},a_{L:L+H}\mid o_{0:L},c,q),
$$

where $c$ is the instruction, $q$ is robot state, $L$ marks the observation-history boundary, and $H$ is the prediction horizon. This notation suppresses implementation details such as different video and action sampling rates.

## 2. Joint Flow Matching

The lecture's main derivation uses two indices: $k$ for a trajectory chunk and $\tau\in[0,1]$ for flow time. Flow time describes the noise-to-data transformation, not elapsed robot time.

Let $z_1^{(k)}$ be a clean video-latent chunk and $z_0^{(k)}$ an independently sampled noise chunk. Likewise, $a_1^{(k)}$ contains clean normalized actions and $a_0^{(k)}$ contains action noise. Construct

$$
z_\tau^{(k)}=(1-\tau)z_0^{(k)}+\tau z_1^{(k)},
\qquad
a_\tau^{(k)}=(1-\tau)a_0^{(k)}+\tau a_1^{(k)}.
$$

At $\tau=0$ the inputs are noise; at $\tau=1$ they are data. Video and actions in a chunk share the same flow time. Differentiating gives the supervised velocity targets:

$$
v_z^*=z_1^{(k)}-z_0^{(k)},\qquad
v_a^*=a_1^{(k)}-a_0^{(k)}.
$$

The model receives the noisy chunks, flow time, instruction, robot state, and clean previous video context $C_k$. A schematic objective is

$$
\mathcal L=\mathbb E\left[
\|u_\theta^z(z_\tau^{(k)},a_\tau^{(k)},\tau,c,q,C_k)-v_z^*\|_2^2
+\beta\|u_\theta^a(z_\tau^{(k)},a_\tau^{(k)},\tau,c,q,C_k)-v_a^*\|_2^2
\right].
$$

Here $\beta$ denotes a generic modality weight; this is explanatory notation rather than an exact reproduction of the implementation's reductions and weights. The loss compares predicted and target velocities in their respective spaces. It does not compare action values with video pixels.

Although each sampled noise-data pair defines a straight interpolation, the learned velocity field depends on the noisy input and context. A generated trajectory need not follow one fixed straight line to a known target.

## 3. Autoregression Across Chunks

Generation combines two processes:

1. Within a chunk, iteratively integrate the learned velocity field from noise toward video and action samples.
2. Across chunks, condition on prior clean visual context and reuse attention keys and values through a KV cache.

Training supplies clean context from the dataset. At deployment, actual observations are fed back after action execution, replacing imagined visual context in the cache. This reduces drift from conditioning indefinitely on the model's own imagined world; it does not eliminate all prediction or control errors. The [paper's architecture section](https://arxiv.org/html/2602.15922v1) describes this feedback mechanism.

## 4. Inference Cost

The lecture identifies the large backbone and iterative denoising as major bottlenecks. It reports a 38-fold inference speedup and approximately 7 Hz operation through combined model and system optimizations. These are setup-dependent results. Action-chunk generation frequency, video frame rate, and low-level motor-control frequency must be distinguished; “7 Hz” should not simply be relabeled “seven video frames per second.”

## 5. The Lecturer's SO-101 Fine-Tuning Experiment

The transcript reports an adaptation using LeRobot-style observations, actions, and state, including a conversion pipeline and low-rank adaptation (LoRA).

| Item | Lecturer's report |
| --- | --- |
| Pilot hardware and duration | Two H100 GPUs for about 2.5 hours |
| Pilot LoRA rank | 4 |
| Pilot cost | About $84 |
| Longer run | About 12 days using four H100 GPUs |
| Dataset | A public “Ricky” dataset; exact repository not supplied |

The transcript gives inconsistent episode counts: about 400 initially and 715 later, alongside roughly 179,000 rows. These notes preserve that uncertainty rather than inventing a dataset identifier or treating rows as episodes.

The lecturer reports decreasing loss and plausible generated trajectories. Those observations do not establish successful closed-loop cube picking. The cited adaptation repository and precise dataset revision would be needed to reproduce the experiment.

## 6. Evaluating an Adaptation

A practical evaluation should separate held-out velocity loss, visual plausibility, and real robot task success. It should also check action normalization, joint ordering, temporal alignment, and control latency: an attractive predicted video can accompany incorrect motor commands.

Video-only transfer and paired observation-action fine-tuning are different settings. The lecture's SO-101 procedure uses action-bearing data and should not be described as evidence that a new robot can be controlled from unpaired video alone.
