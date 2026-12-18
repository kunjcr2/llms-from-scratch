# 12. Evaluation

Evaluation turns an abstract goal such as reasoning, useful conversation, or safety into a concrete measurement based on prompts, environments, and scoring rules. That translation is difficult: a metric captures particular aspects of a goal, and the metrics that researchers optimize can shape how models are developed. Begin by stating the intended decision and what behavior would support it.

Even the question “which model is good?” has several answers. Exam scores measure performance on specified questions; inference cost matters for deployment; human preferences measure a particular population's judgments; usage and purchasing reflect economic choices. None alone defines overall quality. Usage data from one platform, for example, describes its users rather than all model users.

## 1. Log loss and perplexity

An autoregressive language model assigns probability to a sequence through `p(x) = ∏ₜ p(xₜ | x_<t)`, where `x_<t` denotes the preceding tokens. For a test sequence of `T` tokens, the average negative log likelihood and perplexity are

```text
L = -(1/T) Σₜ log p(xₜ | x_<t)
perplexity = exp(L)
```

Lower values indicate that the model assigns more probability to the observed tokens. Training usually minimizes token-level log loss, so held-out loss is a direct and smoothly varying measure useful for development and scaling studies. Historical benchmarks included Penn Treebank, WikiText-103, and the One Billion Word Benchmark; a typical setup trained and tested on separate splits of the same distribution. GPT-2 instead trained on WebText and evaluated zero-shot on other established datasets, emphasizing generalization across datasets. Such results can still be affected by overlap with training data.

There is a theoretical argument for improving log loss: if test text follows a true distribution `q`, then its expected log loss under `p` is `H(q) + KL(q || p)`. It is minimized when `p` matches `q`; the minimum **log loss** is the entropy `H(q)`, and the corresponding perplexity is `exp(H(q))`. This is an idealized distribution-matching argument, not proof that finite improvements in perplexity yield any particular capability or aligned behavior.

### What perplexity does and does not emphasize

Perplexity scores every evaluated token. For “Stanford was founded in 1885,” predicting the year might be important to a knowledge task, while predicting the sentence's first word may be less relevant. Conditional log loss can focus on an answer or selected continuation given a prompt. LAMBADA similarly focuses on completing a word that requires wider context; HellaSwag asks the model to choose a plausible continuation. These are related to likelihood-based prediction, although answer accuracy and perplexity are different metrics.

Comparisons need consistent preprocessing and units. Token-level perplexities with different tokenizers are not directly comparable without an appropriate common normalization. For a leaderboard that accepts submitted log probabilities, organizers must also trust or verify that the reported numbers come from a normalized probability distribution: a system that reports probability one for every answer would otherwise appear perfect. Some model families cannot provide an exact likelihood and instead report a bound.

## 2. Exam benchmarks

Exams offer control over topics and difficulty and can have unambiguous answers. They are useful for measuring specific knowledge and reasoning under a repeatable protocol.

- **MMLU:** questions across 57 subjects. Early evaluation used few-shot examples in the prompt, and larger GPT-3 models performed well above chance. As models improved, high scores made it less discriminating at the frontier.
- **MMLU-Pro:** removes some noisy or trivial items and increases the number of answer choices, making the task harder. Chain-of-thought prompting changes the evaluation protocol as well as the observed score.
- **GPQA:** difficult expert-authored questions reviewed by other experts and tested on non-experts with search access. Its Diamond subset applies additional quality criteria. A hard, carefully reviewed question is still not immune to errors or contamination.
- **Humanity's Last Exam:** a more difficult, multidisciplinary and multimodal collection with multiple-choice and short-answer questions. The lecture describes expert review and a private held-out portion intended to reduce contamination.

The lecture illustrates a recurring cycle: a new benchmark starts hard, scores rise, and researchers create a more challenging successor. A saturated benchmark can still be useful for smaller models or scaling studies. Exact leaderboard scores change with models and evaluation protocols and should be treated as snapshots.

Multiple choice can be made very difficult; its limitation is that it constrains the kinds of questions and answers represented. Real users often ask open-ended, ambiguous questions with no single correct response. Even on exams, results depend on the protocol: one can compare answer likelihoods or generate a response and extract an answer. Prompting, reasoning budget, and answer extraction can materially change reported accuracy.

## 3. Open-ended chat and human preference

For a question like “What herbs work in a beet and cheese salad?”, exact match against one reference is a poor measure: many responses could be useful. Chatbot Arena's approach is to show a user anonymized responses from two models and ask for a preference, including ties. Pairwise comparisons can distinguish similar outputs more reliably than asking a judge for an absolute score such as 7 versus 8.

An Elo-style or Bradley–Terry preference model maps rating differences to predicted win probabilities, for example

```text
P(A beats B) = 1 / (1 + 10^((R_B - R_A)/400)).
```

Ratings can be fitted from observed comparisons without having every model answer every prompt. A connected comparison graph supports comparisons across the pool, although sparse or uneven comparisons still lead to uncertainty. New models and prompts can be incorporated as comparisons arrive. Ratings summarize preferences within the sampled setting, not an absolute unit of intelligence.

Arena's prompts come from actual users, which gives them practical relevance, but participants are self-selected and may not represent the intended deployment population. Votes can also be manipulated. A user may know whether an answer satisfies their intent but may lack the expertise to identify a subtle error. Presentation, verbosity, and sycophancy can therefore influence preferences alongside correctness.

## 4. LLMs as judges

AlpacaEval compares a model's answer against a baseline response using an LLM judge and reports a win rate. This is faster to scale than collecting human votes, but the judge can introduce its own biases, including favoritism toward a model family or longer answers. The lecture describes how length bias encouraged leaderboard gaming and how later length-controlled evaluation used a regression-based adjustment. An adjustment addresses the modeled bias; it does not guarantee a bias-free judge.

WildBench combines prompts sourced from human–chatbot conversations with an LLM judge and prompt-specific checklists. A rubric makes the judgment more concrete: instead of asking only “is this good?”, specify the aspects of the task the answer should satisfy. Rubrics can also improve human evaluation. Multiple independent judges and careful inspection can expose disagreement, although agreement does not prove correctness.

To evaluate a metric, researchers may check its correlation with human preferences or another established metric. The lecture cites a high AlpacaEval–Arena correlation for a particular set of models. Such correlation is a sanity check, not universal validity: it may not transfer to new model families or stronger systems, and matching Arena is only the right objective if Arena measures the desired construct.

## 5. Agentic evaluation

An agent is a model operating through a scaffold: instructions and control logic determine tool access, how calls are made, how history is managed, and when to stop. Agent benchmarks evaluate this **combined system**, not just the base model. The same model can perform differently with different scaffolds, tools, time limits, or compute budgets.

- **SWE-bench:** given a repository and issue, produce a patch. Tests check whether previously failing behavior is fixed and existing behavior is preserved. SWE-bench Verified is an audited subset intended to address quality issues in the original tasks.
- **Terminal-Bench:** solve diverse tasks through a terminal environment; tasks can involve long sequences of commands and varied expertise.
- **CyBench:** solve capture-the-flag cybersecurity challenges in controlled environments. Extracting the designated flag serves as an objective success signal.
- **MLE-bench:** perform machine-learning engineering tasks based on competitions, including exploring data, writing and training models, and submitting results for grading.

Scaffolds can help through explicit plans and checklists, delegation with scoped context, persistent files, and strategies for managing long histories. These decisions can be optimized for a particular model. Report the scaffold and environment when interpreting results; attributing the full score to the model alone obscures a major part of the system.

Automatic tests make agent evaluation practical but are not complete specifications. A patch can pass the available tests while remaining incorrect, and an environment or grader can have loopholes. Inspect both successful and failed traces and examine whether the agent achieved the intended outcome.

## 6. Reasoning and safety

ARC-AGI attempts to test adaptation to unfamiliar visual patterns rather than recall of specific facts. Examples provide input–output grids, and a solver must infer a rule for a new grid. Later versions introduce harder tasks and, in ARC-AGI-3, interactive environments. Inputs can be represented visually or as structured text, but spatial reasoning remains important. The lecturer notes large improvements from reasoning-oriented systems on earlier versions.

“Pure reasoning” is an aspiration, not an established separation: tasks still reflect prior assumptions and familiar patterns, and pretraining may supply useful general abilities even when facts are not directly tested. Human-solvable puzzles also do not measure every valuable form of superhuman problem solving.

Safety is similarly multidimensional. HarmBench examines responses to harmful requests, while AIR-Bench organizes a broader set of risks using policies and regulatory frameworks. Jailbreak evaluation probes whether adversarial inputs can circumvent intended behavior; the lecture notes that attacks optimized against one model have sometimes transferred to others. Refusal on a prompt is only one observable outcome and does not settle the broader safety question.

Risks include unreliable answers in high-stakes settings, sycophancy, misuse, and social effects. Context and local norms matter. Capabilities can also be dual-use: cybersecurity tools may support authorized defense or malicious intrusion. A meaningful safety evaluation must specify the harm, user, environment, and success criterion.

## 7. Realism, contamination, and scientific validity

**Ecological validity** asks how closely an evaluation resembles the intended use. Exams provide control but may not resemble work. User-submitted chat prompts are more natural but represent a self-selected population. GDPval uses professionally authored occupational tasks; the lecture also describes clinician-authored tasks that differ from medical exam questions. Such evaluations better approximate particular workflows, though they cannot by themselves establish safe real-world deployment.

Real usage data may reveal actual needs and errors, but it raises privacy concerns. Aggregated analysis of interactions can help describe patterns, while access to raw conversations requires appropriate protections and may still be restricted. Realism, privacy, and reproducibility can pull in different directions.

### Train–test contamination

Models trained on large, often undisclosed datasets may have encountered benchmark items. Overlap is not limited to exact copies: a benchmark question may be derived from a source present in training, or close variants and solutions may appear online. A high score alone cannot reveal how much came from generalization versus prior exposure.

The lecture discusses several complementary approaches:

1. **Detect exposure:** investigate suspicious model behavior, such as a preference for the benchmark's otherwise arbitrary question order. Such signals provide evidence, not definitive proof of training on the benchmark.
2. **Report overlap:** ask model developers to disclose checks and justify claims about test-set separation. Confidence intervals address sampling uncertainty, but they do not eliminate contamination bias.
3. **Use fresh evaluations:** draw tasks from new code, papers, or other material after a model's training cutoff. A new publication timestamp is imperfect evidence of novelty because the material may derive from older sources; the relevant cutoff and later training updates also matter.
4. **Keep evaluations private:** use held-out internal material or unpublished personal text. Protect access and consider whether prompts sent to an external service could later enter training. Private data can also support held-out perplexity evaluation without manually creating question–answer pairs.

### Dataset and grader quality

Audits of benchmarks such as MMLU, GSM8K, and SWE-bench have found ambiguous or broken questions, missing context, and inadequate tests. Agentic environments add more ways for grading to fail. The lecture gives an example where an empty response received substantial credit on a benchmark, demonstrating why trivial baselines and grader checks matter.

Always examine examples and outputs, not just aggregate scores. For agents, inspect traces and environment state as well as final grades; automated trace analysis can help locate suspicious patterns but is itself a fallible aid. Report uncertainty and relevant protocol details so that a score can be interpreted and reproduced.

## 8. Choose evaluation for its purpose

A buyer choosing between systems, a researcher studying intelligence, a policy team assessing harms, and a developer seeking actionable feedback need different evidence. Decide whether the object of study is a training method, a model, or an entire deployed agent system. Then choose tasks, data, scoring, and resource constraints that match that decision.

No single benchmark simultaneously guarantees difficulty, realism, reliable grading, broad coverage, and freedom from contamination. Use complementary measurements, disclose their limitations, and inspect concrete failures to check that the evaluation measures the behavior it claims to measure.
