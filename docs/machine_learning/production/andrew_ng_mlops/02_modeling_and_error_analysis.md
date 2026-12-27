# Week 2 · Modeling and error analysis

[Previous week](01_lifecycle_and_deployment.md) · [Course index](README.md) · [Next week](03_data_definition_and_scoping.md)

## 09. [Modeling overview](https://www.youtube.com/watch?v=lHXd2hBnlJk)

Model development cycles through training, evaluation, error analysis, and a targeted change. The change may be to architecture, hyperparameters, features, training examples, or labels. Keep the evaluation setup stable across iterations so improvements can be attributed to what changed.

Use the training set to fit parameters, the development set to choose changes, and a held-out test set to estimate how well the selected approach generalizes. Operational feedback adds a fourth source of evidence after launch. If repeated iteration starts fitting the quirks of the development set, an independent evaluation becomes especially important.

## 10. [Key modeling challenges](https://www.youtube.com/watch?v=oBB47VrQucA)

Training performance tells you whether a model can fit examples it has seen. Development performance tells you whether it generalizes to the development distribution. Business outcomes tell you whether predictions make a workflow better. Strong results at one level can coexist with failures at the next.

For example, a product classifier can perform well on catalog photos and poorly on user-uploaded photos. It can also classify correctly without saving any review time if operators still have to inspect every item. Validate representative inputs and measure the downstream action the prediction changes.

## 11. [Why low average error can hide serious failures](https://www.youtube.com/watch?v=fiDmWKh_WeQ)

Treat overall performance as a weighted average across cases. If 98% of support tickets have a 1% routing error and the remaining 2% have a 40% error, the aggregate error is 1.78%. That aggregate can look acceptable while an important segment faces a 40% error rate.

Evaluate rare, costly, and operationally important slices explicitly. Report the number of observations alongside each result. Use metrics that reflect the consequences of specific mistakes, such as false negatives on urgent tickets, and define minimum acceptable performance for launch-critical slices.

## 12. [Establish a baseline](https://www.youtube.com/watch?v=O5mqR4EFBQk)

A baseline is a reference for evaluating improvements and estimating headroom. Candidates include a simple heuristic, the current production workflow, a previous model, published results on a comparable setup, and measured human performance on tasks like image or speech recognition. For structured data tasks where people cannot make the prediction directly, a rule or existing model may provide a more meaningful reference.

Compare like with like. If people review full calls and the model sees five-second clips, the comparison mixes performance with access to information. Measure baselines on the same evaluation examples, use the same outcome definition, and break them down by slice to identify where improvement is most valuable.

## 13. [Tips for getting started](https://www.youtube.com/watch?v=8Covj8F-NNc)

Build a simple end-to-end system early to test the data, evaluation, and serving assumptions. A majority-class rule, linear model, or available pretrained model can help establish what is feasible while the team learns where the real bottlenecks are.

Use existing research and models as starting points. Check input formats, assumptions, latency, and memory early when the goal is a deployable baseline. A larger offline baseline can also be useful as a feasibility experiment if you record the constraints it would have to meet before release.

For a flexible model, try fitting a tiny training subset as a diagnostic. If it cannot fit a few examples with consistent labels, inspect the input-label pairing, preprocessing, loss, and training loop before investing in a larger run. Evaluate generalization separately on held-out examples.

## 14. [Error analysis example](https://www.youtube.com/watch?v=quEHyoA94rw)

Sample errors from the development set and tag plausible causes. In speech recognition, tags might include competing speakers, clipped audio, a rare proper name, noise, and incorrect reference text. Multiple tags can apply to a single example.

Keep three quantities distinct. The **prevalence** of a slice is its share of all evaluated examples. Its **error rate** is the share of examples in the slice that fail. Its **share of errors** is the fraction of all failures that belong to that slice. Counts from a sample of errors estimate the last quantity. Computing the first two requires a denominator that includes successes. Overlapping slices can account for more than 100% of errors when added together.

## 15. [Prioritizing what to work on](https://www.youtube.com/watch?v=BdZ6bjcixhk)

Estimate how much a proposed change can help and how difficult it is to make. If clipped audio accounts for 30 of 100 errors, fixing every clipped-audio failure could remove at most 30 of those errors on the measured set. If the proposed fix only helps half of them, the estimate drops to 15. A smaller category can still take priority when its failures carry higher cost.

Compare feasible interventions. You might repair segmentation, relabel references, gather better examples, or change the model. Choose a measurable hypothesis, make the change, and rerun both slice and aggregate evaluations so wins in one category do not mask regressions elsewhere.

## 16. [Skewed datasets](https://www.youtube.com/watch?v=BlxnbyvHTyI)

If 1% of 10,000 items are defective, predicting “good” for every item yields 99% accuracy and catches zero defects. Suppose a detector flags 120 items, including 80 actual defects. Its precision is `80 / 120 = 66.7%`, recall is `80 / 100 = 80%`, and F1 is about `72.7%`.

Precision measures how many alerts are correct. Recall measures how many positives you catch. F1 is their harmonic mean, `2 × precision × recall / (precision + recall)`. Inspect how metrics change with the decision threshold. A team that can review 120 items per day has a different operating point from one that can review 1,000. Use realistic prevalence in evaluation because precision depends on the class mix.

## 17. [Performance auditing](https://www.youtube.com/watch?v=o4je1lSpyaw)

Before launch, audit the model on the conditions expected in production. Include groups, devices, environments, and other slices where quality or fairness matters. Define metrics and acceptable thresholds in advance, and report denominators and uncertainty, especially for rare groups.

An error analysis helps choose improvements. An audit determines whether the candidate meets launch requirements and documents the gaps. For example, audit a document classifier on locale, upload channel, and poor-quality scans. If the model falls short on a slice, choose a targeted improvement or route that slice to a validated fallback.

## 18. [Data-centric AI development](https://www.youtube.com/watch?v=k3UYUmp3Bi4)

With a fixed dataset, model-centric work improves the algorithm or training procedure. With a stable model, data-centric work isolates the effect of data changes such as label cleanup and better coverage. Keeping one side stable makes experiments interpretable. In production, both can change over the life of a system.

If annotators disagree on defects or certain lighting conditions are missing from training, compare a data intervention against the baseline model on a fixed, representative evaluation. A larger network may be useful later, once you know what the existing model can learn from cleaner or more relevant data.

## 19. [A useful picture of data augmentation](https://www.youtube.com/watch?v=uot5sbPz1NQ)

Think of new examples as filling a region of input space where performance is weak. If a recognizer already handles quiet rooms but misses commands with road noise, adding more clean recordings has limited relevance to that gap. Mix suitable road noise into clean recordings to make nearby examples more representative of the failing slice.

Choose the transformation after inspecting real errors, and evaluate on real held-out recordings from the target conditions. The experiment should show whether the synthetic variation transfers to the live failure mode.

## 20. [Designing useful augmentations](https://www.youtube.com/watch?v=foCIxwn7VpI)

Check that the transformation is realistic for deployment, that the intended label remains valid or can be transformed correctly, and that the current model needs help with the resulting examples. Brightness changes may preserve a visual defect label. Rotating an image with bounding boxes requires transforming the boxes, and flipping text can change or invalidate its meaning.

Split related originals before generating variants so augmented copies cannot leak into evaluation. Choose an augmentation rate, measure improvement on real target cases, and check established slices for regressions before promoting the model.

## 21. [Can adding data hurt?](https://www.youtube.com/watch?v=O9ZrPXPLmWg)

New examples can change the distribution the model optimizes against. A model with limited capacity may trade off performance across slices when a large new category upweights one type of error. Inaccurate labels, unrealistic synthetic examples, duplicates, and mismatch with serving conditions can also hurt.

Consistently labeled examples are more likely to help when the input contains enough information to determine the target and the model can fit the added variation. For instance, adding ambiguous audio labeled with a word that even a careful listener cannot hear can teach the model a context-dependent guess.

If an augmentation improves noisy speech but hurts clean speech, compare several mixes and inspect both slice results. Try controlled sampling or weighting to reflect the intended production objective. Keep the evaluation mix stable during the comparison so data changes cannot create an apparent win by changing the test itself.

## 22. [Adding features](https://www.youtube.com/watch?v=DTd7TyY7a-0)

For structured inputs, recurring errors may point to missing information. If a forecast repeatedly misses holiday demand, a calendar feature can give the model a signal that past sales alone do not encode directly. Feature design starts with a hypothesis about the information available to make the decision.

Test an ablation with and without the feature. Confirm that its serving-time value, timestamp, and missing-data handling match training. Avoid leakage from information recorded after the prediction, such as using a refund status to predict whether a purchase will be refunded.

## 23. [Experiment tracking](https://www.youtube.com/watch?v=A2bnWAIpLIo)

Record the dataset and split versions, code revision, configuration, seed, preprocessing, model artifact, and metrics for each run. Include slice results and a short description of the hypothesis. A shared log can support early work if it points to immutable inputs and outputs.

For example, when comparing two augmentation ratios, store the training source snapshot, exact augmentation configuration, and fixed evaluation version. Someone investigating a regression should be able to tell which variable changed and reproduce the comparison without guessing.

## 24. [From big data to good data](https://www.youtube.com/watch?v=qOEeK1SNF3k)

Data quality depends on consistent labels, sufficient coverage of important cases, and alignment with how the model will be used. A large collection can still lack the conditions that matter. A small industrial dataset can be valuable when experts define the labels consistently and the examples cover the process variation.

Use error analysis to decide whether to collect, repair, or curate data. Check duplicates, coverage, label consistency, and source changes. Evaluate improvements on the deployment distribution and relevant slices so increasing row count remains a means to better quality.

**Apply it.** Pick a classification task, calculate the performance of a simple baseline, and name two slices where average accuracy might mislead. For one failing slice, write down the first data change you would test and the metric you would keep fixed.
