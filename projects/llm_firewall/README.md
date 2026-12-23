# LLM Firewall Benchmark

This project fine-tunes RoBERTa-large to flag prompt injections and harmful requests. It compares the model with a CPU word baseline and measures whether retraining on missed examples improves performance on a held-out test set.

## Results

The expanded correction pool produced **804 missed positive prompts** for retraining. On the same 1,286 held-out prompts, **v2 performed worse than v1**. Missed positives increased from **14 to 31 out of 692**, and false alarms increased from **2 to 5 out of 594**.

![Expanded run. Missed positives increased from 14 to 31, and benign prompts flagged increased from 2 to 5.](results/held_out_errors.svg)

| Model | Recall | Positive miss rate | Actual false-positive rate | Average precision | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU word baseline | 79.91% | 20.09% | 1.01% | 0.9868 | 88.72% |
| RoBERTa v1 | 97.98% | 2.02% | 0.34% | 0.9985 | 98.76% |
| RoBERTa v2 | 95.52% | 4.48% | 0.84% | 0.9973 | 97.20% |

Recall fell **2.46 percentage points** and test false positives rose **0.51 percentage points**. Both checkpoints had a **0.84% validation false-positive rate** under a 1% budget. The [expanded-run report](results/retraining_comparison_expanded.json) contains the thresholds, confusion counts, and confidence intervals. [How the false-positive budget works](false_positive_rate_explanation.md)

The earlier [local-only run](results/retraining_comparison.json) used 7 missed positives and 14 benign examples for retraining. Both checkpoints missed 8 test positives, and false positives went from 9 to 8. The two runs started with separately trained v1 checkpoints, so their outcomes do not isolate the effect of adding ShieldLM.

## Dataset and experiment

1. The local corpus starts with **14,759 labeled prompts**. Unicode, case, and whitespace normalization identified 1,891 repeated rows and 9 rows in conflicting-label groups. The resulting split has **10,287 training, 1,286 validation, and 1,286 test prompts**. RoBERTa v1 trains on 9,258 training rows and reserves 1,029 for correction. The CPU naive Bayes baseline uses the full training split.
2. The expanded correction pool adds **5,000 positive and 5,000 benign English prompts** from a pinned revision of the ShieldLM training split. The notebook filters overlapping upstream sources, normalized matches with the local corpus, duplicates, and conflicting labels. The CPU audit found 9,454 eligible positive and 20,262 eligible benign prompts before sampling. [ShieldLM dataset card](https://huggingface.co/datasets/dmilush/shieldlm-prompt-injection)
3. V1 scores the **11,029-prompt correction pool** at its validation-calibrated threshold. It missed **17 local positives** and **787 ShieldLM positives**. V2 starts from the saved v1 checkpoint and trains for one epoch on those 804 misses and **1,608 sampled benign prompts**, for 2,412 correction examples.
4. Each checkpoint gets its own validation-calibrated threshold. Both are scored against the same local test set. ShieldLM supplies correction examples only.

## Run on Colab

1. Open [`colab_firewall_benchmark.ipynb`](colab_firewall_benchmark.ipynb) in Google Colab and select an **A100 GPU** runtime.
2. Upload [`benign.json`](data/benign.json) and [`up_mal.json`](data/up_mal.json) to `/content` using Colab's Files panel.
3. Run all cells. The notebook downloads the pinned ShieldLM training split and writes the correction data audit, `retraining_comparison.json`, split manifest, checkpoints, training settings, and latency report to its run directory.

The CPU baseline runs before the GPU cells. Set `EXTRA_CORRECTION_PER_CLASS = 0` for the local-only protocol. [Changes from the original project](fixes.md)

## Scope

The benchmark measures text classification on a mixed-source corpus. Its positive label covers prompt injections, jailbreaks, and harmful requests. Live tool authorization and performance on newly generated prompts are outside this experiment. Similar paraphrases can still span partitions.
