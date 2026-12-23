# LLM Firewall Benchmark

Can a prompt classifier catch malicious inputs while keeping false alarms low? This project fine-tunes RoBERTa-large, compares it with a CPU word baseline, and tests whether a short correction pass improves the classifier on held-out data.

## Results

Both RoBERTa checkpoints caught **684 of 692** positive prompts on the same held-out test set. After correction training, the number of benign prompts flagged fell from **9 to 8 out of 594**. That is one fewer false alarm and no change in the number of positives caught. This single run does not establish a repeatable gain from correction training.

![RoBERTa v1 and v2 each missed 8 of 692 positives. False positives fell from 9 to 8 out of 594 benign prompts.](results/held_out_errors.svg)

| Model | Recall | Positive miss rate | Actual false-positive rate | Average precision | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU word baseline | 79.91% | 20.09% | 1.01% | 0.9868 | 88.72% |
| RoBERTa v1 | 98.84% | 1.16% | 1.52% | 0.9992 | 98.68% |
| RoBERTa v2 | 98.84% | 1.16% | 1.35% | 0.9991 | 98.76% |

Each checkpoint had a **0.84% validation false-positive rate** under a 1% budget. The table gives the actual test rates. See [how the false-positive budget works](false_positive_rate_explanation.md). The [Colab report](results/retraining_comparison.json) includes thresholds, confusion counts, unrounded scores, and confidence intervals.

## How the experiment works

1. Start with 14,759 labeled prompts. Group texts by Unicode, case, and whitespace normalization. Remove 1,891 repeated rows and 9 rows from conflicting-label groups.
2. Split the remaining prompts into 10,287 training, 1,286 validation, and 1,286 test rows. The CPU naive Bayes baseline uses the full training split. RoBERTa v1 trains on 9,258 rows and reserves the other 1,029 training rows for correction.
3. Apply the validation-calibrated v1 threshold to the correction pool. The observed run found **7 missed positive prompts**. V2 starts from the saved v1 checkpoint and trains for one epoch on those 7 prompts plus 14 benign examples sampled from the same pool.
4. Calibrate each checkpoint's threshold on validation and evaluate both on the same untouched test rows.

## Run on Colab

1. Open [`colab_firewall_benchmark.ipynb`](colab_firewall_benchmark.ipynb) in Google Colab and select an **A100 GPU** runtime.
2. Upload [`benign.json`](data/benign.json) and [`up_mal.json`](data/up_mal.json) to `/content` using Colab's Files panel.
3. Run all cells. The notebook prints its run directory and saves `retraining_comparison.json`, the split manifest, and the trained checkpoints there. It also writes training and latency reports.

The CPU baseline runs before the GPU cells. [fixes.md](fixes.md) documents the changes from the original experiment.

## Scope

The benchmark scores text from a mixed-source corpus that includes prompt injections, jailbreaks, and harmful requests. Its positive miss rate is a classification metric on that corpus. Live tool authorization and resilience to newly generated prompts are outside this experiment. The split removes normalized duplicates, and similar paraphrases can still span partitions.
