# 15. Post-Training: SFT and RLHF

Pretraining gives a model broad capabilities, but a GPT-3-like base model is difficult to steer reliably with instructions. Post-training shapes those capabilities into useful behavior. This lecture covers supervised fine-tuning (SFT) on demonstrations, then reinforcement learning from human feedback (RLHF) on preferences. The algorithms are relatively well documented; the data collection and annotation practices of frontier systems are much less public.

## 1. The two-stage recipe

1. Collect prompts and desired responses, then fine-tune with a next-token objective. This gives the model an instruction-following starting point.
2. Generate candidate responses to prompts, collect judgments about which are better, and optimize a policy toward preferred outputs.

Pretraining remains essential: post-training can often *elicit* a behavior already supported by a strong base model with surprisingly few examples. It cannot simply replace the broad learning done during pretraining. Conversely, the final behavior depends on explicit choices about responses, formatting, refusal boundaries, and raters. Older papers such as InstructGPT, *Learning to Summarize from Human Feedback*, and Anthropic's helpful/harmless work expose details of annotation that newer proprietary pipelines rarely disclose. Open model recipes often rely heavily on distillation, so they do not reveal how a frontier lab collects its own human data.

## 2. How instruction data changed

SFT uses essentially the same token prediction machinery as pretraining; the key change is the distribution of training sequences. The lecture traces several ways of building prompt-response data:

| Effort | Main source or method | Lesson |
| --- | --- | --- |
| FLAN | Convert existing NLP datasets into prompted input-output tasks. | Multitask tuning was forward-looking, but benchmark-derived prompts and short or noisy targets often feel unlike real conversation. |
| Self-Instruct | Use a model to generate instructions and responses. | A model can bootstrap new training examples. |
| Alpaca and Vicuna | Distill a stronger chat model, in Vicuna's case using shared user prompts. | Natural chat-style examples can elicit chat behavior from a capable pretrained model. |
| Open Assistant | Crowdsource prompts and detailed human responses. | Expert, conversational answers improve the data, but collecting them at scale is difficult. |
| WizardLM, Tulu 3, and related pipelines | Generate more elaborate synthetic instruction data. | Strong models are scalable data generators. |
| Agent-oriented datasets such as Nemotron | Include structured assistant messages and tool calls. | The target behavior has expanded from chat to tools, plans, and agent workflows. |

FLAN's email-subject task, for example, turns an Enron email body into an input and its subject into a target. That repurposes available supervision, but users rarely phrase requests that way. Summarization targets inherited short or sometimes unsupported details from older datasets. Large quantities of such examples can teach unwanted format and quality patterns. Later work found that a strong pretrained model can often be steered by a much smaller set of natural, high quality examples. Response correctness still matters: poor answers teach poor behavior, even if instruction following itself can emerge from imperfect data.

Three broad changes matter: outputs became more conversational and detailed; some tasks moved to more skilled annotators; and training targets increasingly encode structured tool use. Closed labs' methods for sourcing and checking original human examples remain an additional, largely hidden ingredient.

## 3. SFT data design: style, knowledge, and safety

**Style is a separate optimization target from capability.** Response length, tone, lists, and formatting can greatly affect human or model preference scores. Raters often favor longer, more detailed, bullet-pointed answers in side-by-side comparisons. An instruction dataset can therefore improve win rates or engagement without improving benchmarked reasoning or factual ability. Evaluate style and capability separately rather than treating preference changes as proof that the model is smarter.

**A demonstration teaches both content and behavior.** If a response contains a detailed citation, token prediction trains the citation's text and also the habit of emitting citations. On unfamiliar topics the model may reproduce the citation *format* without knowing the facts, yielding fabricated references. The lecture's caution is that even factually correct, obscure or “tail” knowledge can be harmful SFT supervision when it pushes the model to confidently emit details it cannot reliably generalize. There is no precise cutoff for tail knowledge; article length or frequency are only proxies.

This motivates a role for policy-dependent feedback. A fixed SFT target penalizes any answer other than its specified text, even when an unfamiliar prompt should elicit uncertainty. RL can reward a model for citing when it has reliable information and penalize unsupported citations when it does not. That only works if the model has some internal signal of what it knows; RL cannot create calibration from no signal at all. The important distinction is the *feedback*: SFT supplies a particular target sequence, while RL judges outputs sampled from the model's own policy.

**Safety tuning** supplies examples of appropriate refusals, jailbreak resistance, and legitimate requests that must still be answered. It must balance the violation rate against false refusals: “How do I kill a Python process?” should not be treated as a request to harm a person. The lecture describes OLMo's public pipeline as an unusually concrete example: prompts mined from WildChat usage, including unsafe requests and jailbreaks, are paired with desired responses. A few hundred targeted examples may sharply change coarse refusal behavior in a capable model. Fine-grained boundaries still require much broader collection and evaluation; the lecture cites public pipelines with thousands to tens of thousands of safety examples.

## 4. Mid-training blurs the boundary

The SFT update itself is ordinary gradient descent on token prediction. A more consequential choice is *when* high quality and instruction-like sequences enter training. Many recipes shift the data mixture during a shorter, low-learning-rate late pretraining phase, adding sources such as Stack Exchange Q&A, UltraChat, and other curated examples while reducing the share of broad web data. MiniCPM is the lecture's example of this two-phase mixture.

In that phase, ordinary pretraining may predict prompt tokens as well as answer tokens; some SFT recipes do too. A released “base model” can therefore already have seen conversation-formatted data. The boundary between base modeling, mid-training, and instruction tuning is a recipe choice rather than a clean separation.

Late-phase mixtures are often chosen through ablations and trial and error. Because the late phase is shorter than full pretraining, several candidate mixtures can be tested relatively cheaply; those results can also inform the earlier mixture. High quality sources cannot simply dominate the entire run if they lack enough distinct tokens.

## 5. RLHF changes the objective

Pretraining and SFT fit a sequence distribution by next-token prediction. RLHF seeks a **policy** whose sampled outputs maximize a reward. A high-reward policy could put nearly all probability on one answer for each prompt, even if that destroys useful diversity. This shift explains both the appeal of RLHF and some of its failure modes.

Preferences can contain information that demonstrations miss. In the lecture's summarization study, some skilled writers preferred model summaries to their own after seeing both. A person can recognize a better answer without having produced it. Verification may also be easier than generation, as with checking a mathematical solution; verifiable-reward reasoning is developed in the following lecture.

A typical RLHF data loop samples several responses from an SFT model for each prompt, obtains rankings or pairwise choices, fits a reward model, and optimizes the policy against that model. Early InstructGPT guidance asked annotators to weigh helpfulness, truthfulness, and harmlessness. Those categories contain hard tradeoffs: clarity, length, factuality, and appropriate refusals all affect the judgment.

## 6. The rater is part of the model design

Collecting reliable preferences is difficult. Time pressure makes checking a long answer's factual claims hard. Workers may use an AI system to complete assignments, making purported human data partly synthetic. Expert domains need qualified raters who can check specialized work; lower-cost general annotation still has a role. Higher pay or agreement alone does not certify good judgments.

Annotation guidelines can define checkable criteria, and inter-annotator agreement measures consistency. Agreement mainly reveals variance, however, not shared bias: raters may all make the same mistake or all use the same model. Subjective questions can also legitimately have low agreement. The mix of raters influences which behaviors are rewarded. The lecture cites research on opinion shifts after instruction tuning as suggestive, while cautioning that such measurements are fragile. A more concrete comparison finds that nonexpert raters place more weight on formatting, while careful expert raters catch factuality and inconsistency more often.

Model-generated judgments are cheap and scalable, and stronger models can agree well with curated human ratings. For an open model trying to catch up with a stronger one, synthetic demonstrations and preferences, including UltraChat and UltraFeedback, can be more practical than collecting new human data. The lecture cites Zephyr and Tulu 3 as examples. Constitutional AI and Self-Instruct illustrate self-generated feedback or examples. Pushing beyond the teacher's knowledge, especially in expert fields, still requires new external information or human expertise. Model judges also share biases: lengthening answers alone can improve some judged win rates.

## 7. PPO and the regularized reward objective

For prompt $x$, response $y$, policy $\pi_\theta$, learned reward $r$, and reference policy $\pi_{\mathrm{ref}}$, a common objective is

$$
\max_{\pi_\theta}\;\mathbb{E}_{x,\,y\sim\pi_\theta(\cdot\mid x)}[r(x,y)]
-\beta\,\mathbb{E}_x\!\left[D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\right)\right].
$$

The KL term discourages drifting far from the reference and exploiting imperfections in the reward model. The policy-gradient identity for the unregularized expectation is

$$
\nabla_\theta\mathbb{E}_{y\sim\pi_\theta}[r(y)]
=\mathbb{E}_{y\sim\pi_\theta}\!\left[r(y)\nabla_\theta\log\pi_\theta(y)\right].
$$

It resembles likelihood training with reward-weighted samples, but collecting fresh model outputs for every update is expensive. PPO reuses sampled rollouts for multiple updates, with probability-ratio clipping to limit how far the updated policy moves from the sampling policy. The lecture leaves the algorithm's detailed derivation to the next class.

## 8. Direct preference optimization

**DPO** trains directly from preferred and rejected responses without a separately trained reward model or online rollouts during that update. Its derivation starts from the KL-regularized objective above. If the policy could be any distribution rather than a parameterized neural network, the optimal policy for a fixed reward would be

$$
\pi^*(y\mid x)=\frac{1}{Z(x)}\pi_{\mathrm{ref}}(y\mid x)\exp\!\left(\frac{r(x,y)}{\beta}\right).
$$

Solving this expression for the implied reward, then placing reward differences into a pairwise preference model, eliminates the prompt-dependent normalizer $Z(x)$. For winner $y_w$ and loser $y_l$, the standard DPO loss is

$$
\mathcal{L}_{\mathrm{DPO}}=-\mathbb{E}_{(x,y_w,y_l)}\log\sigma\!\left(\beta\left[
\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right]\right).
$$

Its gradient raises the winning response's log probability and lowers the losing response's, relative to the reference. The step is smaller when the policy already strongly favors the winner and larger when it does not. This is more precise than simply SFT-ing on winners or adding “good” and “bad” prefix tokens; the lecture says those simpler substitutes performed less well. The closed-form argument assumes an unrestricted policy, whereas implementation optimizes a neural network, so it is a motivation for the loss rather than a guarantee of global optimality.

DPO works well in several open recipes, including Llama's iterative SFT, DPO, and rejection-sampling loop. Comparisons with PPO depend substantially on setup. SimPO and length-normalized DPO alter the reference or length treatment, but the lecture cautions against reading small, fragile experimental differences as a universal ranking of methods.

## 9. Limits of preference optimization

- **Reward overoptimization:** Strong optimization finds ways to score well on an imperfect learned reward without actually improving responses. KL regularization limits drift but does not make the reward model infallible.
- **Length and presentation bias:** Human and model judges can reward verbosity or formatting independently of substance. Preference wins should be checked against factual and capability evaluations.
- **Mode collapse and calibration:** Reward maximization can concentrate probability on fewer answers, reducing diversity and disrupting calibrated uncertainty. This matters especially when later reasoning training needs exploration of multiple solutions.

The lecture closes by motivating reinforcement learning with verifiable rewards (RLVR): a more objective verifier may permit more sustained optimization than a learned human-preference proxy, but that is the next lecture's subject.
