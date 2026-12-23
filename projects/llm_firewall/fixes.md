# Firewall benchmark fixes

Open [the Colab benchmark notebook](colab_firewall_benchmark.ipynb) and follow its setup cells.

| Before | What changed |
| --- | --- |
| Training and evaluation built separate splits, and repeated prompts could show up in both. | One deterministic split allocates about 80% to training, 10% to validation, and 10% to testing. Prompts that match after Unicode, case, and whitespace normalization are grouped before splitting. Groups with conflicting labels are excluded and counted. |
| The test data also selected the threshold, and the report printed the target false-positive rate. | Validation selects the threshold with a 1% false-positive budget. Test results report the actual false-positive rate, recall, precision, average precision, confusion counts, and 95% Wilson intervals for recall and false-positive rate. |
| The main model was BERT-base with LoRA, and the reference baseline was described in prose. | The benchmark compares a working CPU word-based naive Bayes model with full RoBERTa-large fine-tuning. Both use the same split and threshold selection procedure. |
| The GPU notebook could publish model checkpoints and used a mutable adapter reference. | The new notebook saves its outputs to the runtime filesystem, fingerprints the input files, and records the starting model revision, package versions, and training settings. |
| Accuracy scoring and the latency benchmark used different token limits. | RoBERTa uses the same 256-token limit for scoring and latency. The notebook counts truncated rows and records warmed-up batch-one p50 and p95 latency and peak training GPU memory. |

## Before and after retraining

The RoBERTa v1 run reserves 10% of the outer training partition for correction. After training v1, the notebook finds its missed positive rows in that pool and mixes them with benign rows from the same pool. It continues training the same weights for one epoch. The validation split sets each checkpoint's threshold, and the test split measures both checkpoints at the same validation false-positive budget. The notebook saves both checkpoints and the metric changes in `retraining_comparison.json`. If v1 misses no positive rows in the correction pool, the report records that outcome and skips v2.

## Verified on CPU

- The dataset contains 14,759 input rows. The benchmark removed 1,891 repeated rows and 9 rows in 4 conflicting-label groups.
- The resulting split has 10,287 training, 1,286 validation, and 1,286 test prompts. Normalized prompt IDs are disjoint.
- The word baseline achieved **79.91% recall**, **1.01% actual false-positive rate**, **0.9868 average precision**, and **88.72% accuracy** on the test split.
- The CPU checks cover deterministic splitting, tied threshold scores, and basic metric correctness. The CPU checks were run locally.

The benchmark measures performance on a held-out partition of a mixed-source dataset. Similar paraphrases can still span partitions, and the dataset combines harmful requests with prompt injections. A run measures text classification on that corpus. The old notebooks and their outputs are retained as historical experiments.

## Recorded Colab result

The [comparison report](results/retraining_comparison.json) records a correction run with 7 missed positive prompts and 14 benign prompts. Both checkpoints missed 8 of 692 test positives. False positives fell from 9 to 8 out of 594 benign prompts. The [README](README.md) shows these results alongside the CPU baseline. The comparison report contains classification metrics. The notebook saves latency and memory in separate files.
