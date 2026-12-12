# World Models From Scratch - Lecture 14

## Video Planning, Visual Subgoals, and Joint Policies

Lecture 14 surveys ways to turn visual predictions into robot actions, leading toward DreamZero in Lecture 15. The organizing distinction is how actions are obtained.

## 1. Three Routes from Observation to Action

| Approach | Prediction | How actions are chosen |
| --- | --- | --- |
| Action-conditioned dynamics | Future states given candidate actions | MPC search or a separately learned policy |
| Visual planning | Future frames or subgoal images given an instruction | Inverse dynamics or a goal-conditioned controller |
| Joint world-action modeling | Future observations and actions together | Read actions from the shared model |

These are useful categories rather than rigid boundaries. MPC is an optimization procedure and need not contain a learned policy network. DINO-WM also uses pretrained DINOv2 features, so it is inaccurate to say that all earlier methods lack internet pretraining. The newer methods emphasize generative video priors.

## 2. UniPi: The Plan Is a Video

[UniPi](https://research.google/blog/unipi-learning-universal-policies-via-text-guided-video-generation/) conditions video generation on a current image and language instruction. An inverse dynamics model translates the visual plan into actions:

$$
\hat o_{t+1:t+H}\sim p_\theta(\cdot\mid o_t,c),
\qquad
\hat a_t\sim p_\psi(\cdot\mid \hat o_t,\hat o_{t+1}).
$$

The lecture describes a video diffusion network that denoises a sequence, with the initial image and text supplying context. Temporal processing models changes across frames. Hierarchical temporal super-resolution first makes a sparse plan, then inserts intermediate frames.

Video pretraining can use data without motor labels. Learning the action interpreter still requires suitable action supervision for the environment or robot. A visually plausible plan can also be physically impossible to execute.

## 3. Combinatorial Generalization

The lecture illustrates held-out combinations of familiar operations: recolor a block using a colored surface or container, then place it in a requested spatial relation. Success requires composing learned transformations and relations rather than replaying a single training instruction.

This evaluates generalization within a designed environment. It does not show that arbitrary video generation reliably respects physical constraints.

## 4. SuSIE: Generate a Subgoal Image

[SuSIE](https://subgoal-image-editing.github.io/) uses an image-editing model to propose an intermediate visual goal. A low-level goal-reaching policy then acts toward it, and the process repeats. Its InstructPix2Pix initialization is fine-tuned for predicting useful future observations; a generic image editor alone is not a robot planner.

The lecture contrasts generating a whole video with generating one subgoal:

$$
g_t\sim p_\theta(g\mid o_t,c),\qquad
a_{t:t+K-1}\sim\pi_\phi(\cdot\mid o_t,g_t).
$$

Here the low-level controller is a goal-conditioned diffusion policy that generates action chunks. Repeatedly observing the environment allows feedback after execution.

**Inverse dynamics** infers actions from a transition between states or observations. **Inverse kinematics** solves for robot joint configurations from a desired end-effector pose. They are different problems. A goal-conditioned policy can serve a related transition-to-action role without being identical to UniPi's adjacent-frame interpreter.

## 5. Connection to Pi 0.7

The lecture connects visual subgoals to **Pi 0.7**, where a high-level policy provides subtask instructions and a world model supplies subgoal images to the action policy. The [official Pi 0.7 description](https://www.pi.website/blog/pi07) shows this hierarchy; its [technical report](https://www.pi.website/download/pi07.pdf) describes the BAGEL-based world model.

The lecturer interprets this as a connection to SuSIE and HiP. Architectural similarity and overlapping authorship alone do not prove direct historical influence. The air-fryer and folding examples illustrate proposed future states guiding execution; they do not establish unrestricted reasoning or universal transfer across embodiments.

## 6. HiP: Compose Models at Different Levels

[HiP](https://hierarchical-planning-foundation-model.github.io/) combines an LLM for language subgoals, a video model for visual plans, and inverse dynamics for actions. Iterative refinement seeks agreement across the hierarchy so that a plan satisfies both the task and execution constraints.

The lecture's key lesson is that generating reasonable language steps is insufficient: those steps must also correspond to feasible visual transitions and motor behavior.

## 7. GR-1, GR-2, and Video Prediction Policy

The lecture presents GR-1 and GR-2 as shared causal Transformer policies that predict future visual content and actions. [GR-2](https://arxiv.org/abs/2410.06158) scales video-language pretraining to 38 million clips before robot fine-tuning. They are examples of shared prediction architectures, so joint prediction is not exclusive to the later DreamZero section.

[Video Prediction Policy (VPP)](https://arxiv.org/abs/2412.14803) conditions a robot policy on predictive visual representations from a video diffusion model. The lecture emphasizes using intermediate features instead of requiring a fully decoded video as the interface to the action policy.

## 8. Why Move Toward Joint World-Action Models?

A separate visual planner and controller can disagree about what a robot can execute. A shared model offers a way to learn video-action alignment directly, though it still needs robot data and can still hallucinate physical outcomes.

DreamZero, covered next, jointly generates video and actions using a video diffusion backbone. The lecture's discussion of commercial systems such as Rhoda AI is explicitly speculative about unpublished implementation details and is not used here as architectural evidence.
