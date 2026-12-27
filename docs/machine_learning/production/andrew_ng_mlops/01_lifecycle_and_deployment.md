# Week 1 · Lifecycle and deployment

[Course index](README.md) · [Next week](02_modeling_and_error_analysis.md)

## 01. [Welcome](https://www.youtube.com/watch?v=NgWujOrCZFo)

A production ML system includes the model, the data and software that supply its inputs, the service or job that runs inference, and the workflow that acts on predictions. Each part can determine whether a model creates value. For instance, a transcription model can have acceptable offline word error rate while users abandon it because the first words take too long to appear.

Define success at two levels. Model metrics measure predictive quality. System and product metrics measure whether the full workflow delivers useful results within constraints such as latency, cost, and review capacity. Record both before development so the team can test its assumptions at launch.

## 02. [Steps of an ML project](https://www.youtube.com/watch?v=e69ZWbbsGng)

| Stage | Decision | Example deliverable |
|---|---|---|
| Scoping | Which user problem and decision are worth improving? | A target outcome, a baseline workflow, and launch constraints |
| Data | What inputs and labels represent the decision? | A versioned dataset and label guidelines |
| Modeling | Which changes improve the metric and the slices that matter? | A baseline, error analysis, and comparisons |
| Deployment | How will users receive predictions and how will the team respond to failures? | A rollout, monitoring, and rollback plan |

Treat the stages as a loop. A pilot may show that the input you trained on arrives too late in production. That finding sends you back to the data and modeling stages to build a model around inputs available at decision time.

## 03. [Speech recognition case study](https://www.youtube.com/watch?v=YJsRD_hU4tc)

Suppose a voice product needs to turn speech into commands. Scope the supported languages, devices, ambient conditions, and end-to-end response time first. These choices determine which audio to collect, how to segment clips, and what annotators should do with partial speech, overlapping speakers, and unintelligible audio.

Build a recognizer and evaluate both overall word error rate, `(substitutions + deletions + insertions) / reference words`, and slices like quiet rooms versus vehicle cabins. Then check whether recognition errors actually change command execution. Missing a filler word and interpreting “pause” as “play” have very different product costs.

After release, new microphones or background conditions may create errors absent from development data. Log relevant conditions with appropriate controls, collect reviewed examples, and test updates against both the new cases and established slices.

## 04. [Course outline](https://www.youtube.com/watch?v=1zhmudvZAs4)

The course follows three production decisions. First, decide how predictions will reach users and how to observe failures. Second, use baselines and error analysis to choose improvements. Third, define data and project scope precisely enough that a team can collect examples, reproduce results, and decide when to launch.

The order of the lessons starts with deployment. In a project, use what you know about the deployment environment during scoping and data design. A requirement such as running offline on a phone can change feasible architectures, data collection, and how monitoring works.

## 05. [Key deployment challenges](https://www.youtube.com/watch?v=UyEtTyeahus)

Training data and live data can diverge. **Data drift** means the distribution of inputs changes, such as when a traffic camera moves to a different angle. **Concept drift** means the relationship between inputs and the target changes, such as when a policy revision changes which applications qualify. These changes can occur together. Unlabeled input monitoring can reveal some input changes. Confirming changes in predictive quality generally requires outcomes, human review, or other direct evidence.

Deployment also needs an explicit serving contract. Decide whether predictions are batch or online, what happens if an input is missing, and what latency, load, cost, and availability the system must support. Verify preprocessing and feature availability at inference time. A stronger offline model can still be a poor choice if it exceeds the latency budget or depends on data that arrives after the decision.

## 06. [Deployment patterns](https://www.youtube.com/watch?v=ErNp43wcudY)

| Pattern | How it works | What to inspect |
|---|---|---|
| Shadow | Run the candidate on live inputs while the existing workflow decides | Latency, resource use, prediction differences, and agreement with reviewed outcomes |
| Canary | Route a small share of eligible traffic to the candidate | Quality and operational guardrails on real decisions before increasing exposure |
| Blue-green | Keep two production environments ready and switch routing between them | Compatibility with shared state and whether traffic can return to the old environment |
| A/B test | Randomly assign eligible traffic to control and treatment | Whether the candidate changes a predefined user or business outcome |
| Human assistance | Present a prediction for a person to review | Override rates, review time, and errors people miss after seeing the suggestion |
| Partial automation | Automate cases that meet a validated policy and route the rest for review | Coverage, errors in automated cases, and review backlog |

For example, shadow a support-routing model before giving it authority to route tickets. Canary it on eligible queues with a staffed fallback. Define thresholds and an owner for rollback in advance. If confidence governs which tickets are automated, validate observed error rates at the chosen threshold because confidence scores can be miscalibrated.

## 07. [Monitoring](https://www.youtube.com/watch?v=hq_XyP9y0xg)

Monitor infrastructure signals such as request volume, latency percentiles, timeouts, and resource use. Track input and output signals such as missing features, input length, class frequencies, and confidence. Track quality when labels arrive, and report the delay and fraction of requests represented by those labels.

Start with signals tied to plausible failures. A jump in empty transcripts can indicate bad audio or a serving regression. Break the signal down by device, client version, and region to localize the issue. Assign an owner and a response to alerts. A drift alert can trigger investigation or labeling, while a breached error or latency guardrail may justify rollback.

## 08. [Pipeline monitoring](https://www.youtube.com/watch?v=79UqdjnPEZ0)

Models often sit in a chain. In a speech system, voice activity detection selects segments, the recognizer produces text, and a command parser acts on it. If the first stage drops quiet words, the recognizer receives incomplete audio and retraining it may do little.

Monitor the handoffs as well as end-to-end quality. Check contracts between stages, including schema, units, ranges, missingness, and freshness. Use correlated request identifiers and component versions to narrow down failures. If aggregate command success falls, compare input audio, segment duration, and transcription errors for affected devices before choosing which stage to fix.

When quality requires periodic retraining, capture representative production examples and join them with feedback as it becomes available. The model can shape what gets labeled. For instance, reviewers may only see items it flagged. Sample from unflagged cases too if you need to estimate missed positives. Apply validation and quality gates before routing traffic to a retrained model.

**Apply it.** For an existing ML service, write down the action triggered by its prediction, one guardrail that would stop a rollout, and the first two signals you would inspect if quality fell.
