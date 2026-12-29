# LLM Firewall Benchmark

This project fine-tunes RoBERTa-large to flag prompt injections and harmful requests. It compares the model with a CPU word baseline and measures whether retraining on missed examples improves performance on a held-out test set.

## Results

[RESULTS.md](RESULTS.md) tracks the CPU baseline and the one-round, iterative, replay, and GRPO experiments. Direct GRPO trailed supervised v1 by 17.92 percentage points of recall at the same measured false-positive rate.

The [saved benchmark outputs](results/) include comparison JSON files, loss traces, and charts.

## Dataset and experiment

1. The local corpus starts with **14,759 labeled prompts**. Unicode, case, and whitespace normalization identified 1,891 repeated rows and 9 rows in conflicting-label groups. The resulting split has **10,287 training, 1,286 validation, and 1,286 test prompts**. RoBERTa v1 trains on 9,258 training rows and reserves 1,029 for correction. The CPU naive Bayes baseline uses the full training split.
2. The expanded correction pool adds **5,000 positive and 5,000 benign English prompts** from a pinned revision of the ShieldLM training split. The notebook filters overlapping upstream sources, normalized matches with the local corpus, duplicates, and conflicting labels. The CPU audit found 9,454 eligible positive and 20,262 eligible benign prompts before sampling. [ShieldLM dataset card](https://huggingface.co/datasets/dmilush/shieldlm-prompt-injection)
3. V1 scores the correction pool at its validation-calibrated threshold. Correction training uses missed positives and sampled benign prompts. The replay and GRPO notebooks also include positive prompts that v1 already flags from its original training split.
4. Each checkpoint gets its own validation-calibrated threshold. Both are scored against the same local test set. ShieldLM supplies correction examples only.

The [dataset preparation notebook](dataset_cleaning.ipynb) and [raw source samples](raw_data/) document the origin of the two checked-in JSON inputs.

## Run on Colab

1. Open [`colab_firewall_benchmark.ipynb`](colab_firewall_benchmark.ipynb) in Google Colab and select an **A100 GPU** runtime.
2. Upload [`benign.json`](data/benign.json) and [`up_mal.json`](data/up_mal.json) to `/content` using Colab's Files panel.
3. Run all cells. The notebook downloads the pinned ShieldLM training split and writes the correction data audit, `retraining_comparison.json`, split manifest, checkpoints, training settings, and latency report to its run directory.

The CPU baseline runs before the GPU cells. Set `EXTRA_CORRECTION_PER_CLASS = 0` for the local-only protocol.

## Iterative benchmark

The separate [v1?v4 Colab notebook](colab_firewall_iterative.ipynb) divides the correction pool into three disjoint rounds, then compares all four checkpoints on the same held-out set. It uses training batches of 32, evaluation batches of 64, and logs every 25 optimizer steps. The notebook saves the full Trainer logs, loss CSV, comparison metrics, and both charts in `firewall_reports.zip`. The final cells start the browser download and let you release the runtime after it finishes. Enable `SAVE_RUN_TO_DRIVE` to save the ZIP and model checkpoints to Drive before automatic shutdown.

## Positive replay experiment

The [replay Colab notebook](colab_firewall_replay.ipynb) starts two retraining branches from the same v1 checkpoint. Both branches use the same missed positives and benign prompts, class balance, and optimizer steps. The correction-only branch repeats a sample of the misses. The replay branch replaces those repeats with positive prompts from v1's original training set that v1 already catches. The notebook records paired changes on the held-out test set, including how many positives each branch newly catches or misses.

## GRPO experiment

The [GRPO Colab notebook](colab_firewall_grpo.ipynb) defaults to training v1 directly with GRPO and comparing it with supervised v1. Both start from identical weights and use the same 9,258 examples and optimizer-step budget. Set `EXPERIMENT_MODE = 'correction'` to apply GRPO to an already supervised v1 using the correction pool. See the [direct comparison](RESULTS.md#direct-grpo-for-v1), the [first correction GRPO result](RESULTS.md#grpo) and the [longer correction follow-up](RESULTS.md#longer-grpo).

## Larger correction pool

The [larger correction Colab notebook](colab_firewall_data_scale.ipynb) trains v1 on the usual **9,258 local prompts**, then scores the full **29,716-prompt** filtered ShieldLM pool. It counts misses among the **9,454 labeled positives** and trains v2 from the saved v1 on those misses, sampled benign prompts, and correctly flagged original positives. Both checkpoints are evaluated on the same local test set. The notebook now uses GRPO for v2, with one optimizer update per correction batch. In the earlier supervised run, v1 missed 861 ShieldLM positives. After correction, v2 missed eight more local test positives at the same false-positive count. In the GRPO run, v2 missed twelve more test positives and flagged two fewer benign prompts than its own v1. [Supervised results](RESULTS.md#full-shieldlm-correction-pool) ? [GRPO results](RESULTS.md#full-pool-grpo-correction)

## Scope

The benchmark measures text classification on a mixed-source corpus. Its positive label covers prompt injections, jailbreaks, and harmful requests. Live tool authorization and performance on newly generated prompts are outside this experiment. Similar paraphrases can still span partitions.
