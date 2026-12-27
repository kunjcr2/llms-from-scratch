# Week 3 · Data definition and scoping

[Previous week](02_modeling_and_error_analysis.md) · [Course index](README.md)

## 25. [Why is data definition hard?](https://www.youtube.com/watch?v=0aDhjrs8FMw)

Data definition specifies what one example represents, what information it contains, and what the desired output means. Even a binary label such as “defective” requires decisions about tolerances, viewpoints, and which flaws matter. A person inspecting an entire part may see defects hidden from a model that receives one image.

Write down the prediction unit, sampling rule, available inputs, the label policy, and how to treat uncertain cases. Test the specification by having people independently label the same difficult examples before collecting at scale.

## 26. [More label ambiguity examples](https://www.youtube.com/watch?v=mzv1mkJRA10)

Annotation can be ambiguous even when people agree on what they see. In speech, a transcript may keep hesitations and partial words or normalize them for readability. In detection, annotators may draw boxes around visible pixels or estimate the full bounds of occluded objects. Each choice changes the target the model learns.

Resolve disagreements using the downstream action. A transcript intended for verbatim review may preserve speech artifacts that a voice-command parser can ignore. Document examples and counterexamples, and provide an uncertain or review outcome for cases the policy cannot resolve reliably.

## 27. [Major types of data problems](https://www.youtube.com/watch?v=s5qFpEPNXEY)

Unstructured inputs like audio and imagery often have labels people can judge, and relevant examples may be collected or augmented. Structured records may require fixing joins, timestamps, missing fields, or outcome definitions. Generating additional structured examples can be difficult when correlations among fields matter.

Dataset size changes the economics. In a small dataset, an inconsistent label can take up a substantial share of a class and may be practical to inspect directly. With a large dataset, use sampled audits, validators, and targeted cleanup where noise is systematic or affects important slices. Clean evaluation labels matter at any scale because they determine what the team trusts.

## 28. [Small data and label consistency](https://www.youtube.com/watch?v=f5sN3xAEAWQ)

If two people label visually similar parts differently, the model gets conflicting supervision. In a set with 50 genuinely borderline parts, a difference in annotator policy can dominate the errors you see on that slice. Adding more labels under the same inconsistent policy can reinforce the conflict.

Have multiple people label a shared sample independently. Group disagreements by reason and check whether the guideline or the available evidence can resolve each one. Clarify the policy, relabel affected examples, and measure on a consistently reviewed evaluation set.

## 29. [Improving label consistency](https://www.youtube.com/watch?v=a-oCxdzFapE)

Select examples that cover everyday cases and known ambiguities. Ask annotators to label them independently, compare why their decisions differ, and record the chosen rule with examples. Recheck agreement on another shared set to see whether the revised rule transfers.

Keep label versions and adjudication decisions. Where possible, have the evaluation set reviewed particularly carefully so model scores reflect the intended task. If the policy changes, document which datasets were migrated and reevaluate old baselines under the new definition before comparing scores.

## 30. [Human-level performance](https://www.youtube.com/watch?v=eW546hpa744)

Human-level performance (HLP) measures how well people perform the task under defined conditions. Use it to gauge improvement headroom and diagnose whether targets are ambiguous or whether annotators have insufficient information. Choose and report who labeled the examples, what they saw, and which reference labels were used.

A human benchmark depends on the task and protocol. If an expert has access to extra sensor readings, their score may help define a business benchmark while saying less about what a model can infer from images alone. On structured prediction tasks with no realistic human equivalent, an existing decision process or model may be the better baseline.

## 31. [Raising human-level performance](https://www.youtube.com/watch?v=Ny970B12IQk)

An apparent human error can be a disagreement with a noisy or inconsistent reference. Clarifying the definition, giving annotators representative examples, and adjudicating hard cases can improve both human agreement and the quality of supervision. That improvement can raise the model's attainable performance by making the target more consistent.

Measure HLP again using a held-out, adjudicated sample. When a revised definition changes labels, compare people and models under the same revised policy. If experts still disagree because the input lacks necessary evidence, consider adding an input, changing the task, or routing those cases for review.

## 32. [Obtaining data](https://www.youtube.com/watch?v=qt9tXjtlQt4)

Inventory existing data, external sources, and new collection or labeling options. For each, check coverage, access, collection and label costs, how soon outcomes arrive, and fit to the production environment. Start with a small sample from candidate sources to test feasibility and write the label policy.

Estimate collection volume from the number of useful examples, especially rare cases. If 0.5% of inspected products show a defect, 20,000 inspections yield about 100 defect examples in expectation. Targeted collection can improve training coverage. Keep a representative evaluation so deployment metrics reflect the natural mix.

## 33. [Data pipelines](https://www.youtube.com/watch?v=gz-44N3MMOA)

A data pipeline ingests examples, validates schema, cleans records, joins or transforms inputs, attaches labels, and produces versioned datasets. An early notebook can establish feasibility. Repeated training and serving benefit from reproducible steps, validation, and dependable handling of late or missing data.

Share transformation logic or verify that offline and online implementations agree. For example, a training job that joins a customer's total purchases at dataset creation may accidentally include purchases after the prediction time. Use the information available as of the historical decision to avoid leakage and reproduce serving conditions.

## 34. [Metadata, provenance, and lineage](https://www.youtube.com/watch?v=hbqxEJisBHo)

| Concept | What to keep | Question it answers |
|---|---|---|
| Metadata | Schema, timestamps, quality stats, device, and versions | What do we know about the dataset and its rows? |
| Provenance | Original source and collection context | Where did these records come from? |
| Lineage | Upstream snapshots and the transforms, joins, and filters applied | How was this artifact produced and which outputs depend on it? |

If a camera firmware change causes mislabeled examples, provenance identifies the affected camera data. Lineage identifies derived training sets and model runs that used it. Store immutable versions and pipeline metadata so the team can find and rebuild affected artifacts.

## 35. [Balanced train, development, and test splits](https://www.youtube.com/watch?v=mFD5hUZubTI)

Maintain enough examples of each important class to measure it. For a small independent dataset with 50 positives and a 20% test allocation, stratified splitting can place about 10 positives in the test set. That prevents random omission but still gives limited precision. One additional miss changes sensitivity by 10 percentage points.

Respect leakage boundaries before class balance. Split related records by user, speaker, machine, or source as appropriate. Use chronological splits when predicting future events. If extra rare cases are needed for diagnosis, report their slice metrics separately from aggregate metrics on a test set representative of deployment.

## 36. [What is scoping?](https://www.youtube.com/watch?v=UEMMOdFbT94)

Scoping defines the problem to solve, who benefits, and how a prediction would improve an existing decision. “Build an image classifier” describes a technique. “Reduce the review time for identifying damaged parcels while keeping missed damage below an agreed threshold” gives the team an action, outcome, and guardrail.

Talk to the people who make or receive the decision. Map the current workflow and its costs. A model only creates value if its output can lead to a useful action within the workflow's constraints.

## 37. [Scoping process](https://www.youtube.com/watch?v=43CZ0HjIC7U)

1. Identify a business or user problem and describe the current workflow.
2. Brainstorm several solutions with the people doing the work.
3. Examine the technical feasibility and potential value of the promising candidates.
4. Agree on milestones, resources, and the evidence needed to proceed.

For delayed support tickets, options could include simpler routing rules, better intake forms, or an ML prioritizer. A short feasibility investigation can reveal whether labels arrive fast enough for supervised learning and whether faster routing would help if staffing is already the bottleneck.

## 38. [Diligence on feasibility and value](https://www.youtube.com/watch?v=opWrnW5v25w)

Estimate feasible performance using relevant existing work, human or heuristic baselines, a small modeling experiment, and an audit of data availability. Check whether deployment constraints such as latency, hardware, and input access invalidate the proposed approach. Time-box the investigation and focus first on assumptions that could stop the project.

For example, test whether reviewers can identify damage from one parcel photo and whether the photo arrives before the shipping decision. If reviewers need multiple angles, the feasibility question shifts to changing the capture workflow or narrowing which damage types the model should handle.

## 39. [Diligence on value](https://www.youtube.com/watch?v=CEBwVqRdKWc)

Translate model metrics into changes in actions, then estimate the outcome. At 10,000 items per month, automating 30% of reviews at two minutes saved per review gives a gross estimate of 6,000 minutes, or 100 hours, before review exceptions, mistakes, and operating costs. Use observed pilot rates and show how the estimate changes under different assumptions.

Include false-positive and false-negative costs, adoption, review capacity, infrastructure, and maintenance. Track a leading model metric and a direct business metric. For example, monitor recall on damaged parcels alongside net review time and the cost of missed damage.

## 40. [Milestones and resourcing](https://www.youtube.com/watch?v=9p7WWapTrpA)

Turn scope into a plan with measurable milestones, owners, and dependencies. A first milestone can validate the dataset and label agreement. A second can require the baseline to meet specified quality and latency thresholds. A pilot can then measure the workflow outcome and decide whether to expand.

Estimate the data, annotation capacity, engineering effort, compute, and cross-team integration each step needs. Specify the decision at each milestone. If the pilot meets quality but review capacity is insufficient, narrow rollout scope or revise the workflow before expanding.

**Apply it.** Draft a one-page scope for a project. Include the current workflow, a decision the prediction would change, the label definition, the evaluation split, a baseline, a value calculation, and a measurable condition for starting a pilot.
