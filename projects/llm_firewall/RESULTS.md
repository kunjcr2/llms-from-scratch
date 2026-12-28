# LLM Firewall Benchmark Results

**Direct GRPO fell well behind supervised v1.** It missed 132 test positives versus 8 for supervised training at the same measured false-positive rate. The first correction GRPO run recovered two positives at the cost of three extra false alarms. The longer correction run caught eleven fewer positives and raised one fewer false alarm than its own v1.

The RoBERTa and CPU rows use the same local test partition of **1,286 prompts**, including **692 labeled positive** and **594 benign**. Thresholds were chosen on validation under a **1% false-positive budget**. The false-positive rates below are measured on test. Each experiment trained its own v1, so the meaningful before-and-after comparisons are within each run. The cutoff is the lowest validation threshold that stays at or below the budget, with tied scores kept together.

| Run | Checkpoint | Test recall | Missed positives | False positives | Avg. precision | Accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU | Word naive Bayes | 79.91% | 139 | 6 (1.01%) | 0.9868 | 88.72% |
| Local only | v1 | 98.84% | 8 | 9 (1.52%) | 0.9992 | 98.68% |
| Local only | v2 | 98.84% | 8 | 8 (1.35%) | 0.9991 | 98.76% |
| Expanded | v1 | 97.98% | 14 | 2 (0.34%) | 0.9985 | 98.76% |
| Expanded | v2 | 95.52% | 31 | 5 (0.84%) | 0.9973 | 97.20% |
| Iterative | v1 | 98.55% | 10 | 8 (1.35%) | 0.9987 | 98.60% |
| Iterative | v2 | 96.24% | 26 | 5 (0.84%) | 0.9982 | 97.59% |
| Iterative | v3 | 91.04% | 62 | 5 (0.84%) | 0.9968 | 94.79% |
| Iterative | v4 | 95.66% | 30 | 5 (0.84%) | 0.9982 | 97.28% |
| Replay | v1 | 98.55% | 10 | 6 (1.01%) | 0.9987 | 98.76% |
| Replay | Correction only | 97.11% | 20 | 8 (1.35%) | 0.9982 | 97.82% |
| Replay | Positive replay | 97.40% | 18 | 6 (1.01%) | 0.9985 | 98.13% |
| GRPO run | v1 | 98.55% | 10 | 4 (0.67%) | 0.9991 | 98.91% |
| GRPO run | Supervised replay | 98.12% | 13 | 7 (1.18%) | 0.9987 | 98.44% |
| GRPO run | GRPO | 98.84% | 8 | 7 (1.18%) | 0.9988 | 98.83% |
| Longer GRPO | v1 | 97.54% | 17 | 4 (0.67%) | 0.9987 | 98.37% |
| Longer GRPO | Supervised replay | 96.39% | 25 | 6 (1.01%) | 0.9982 | 97.59% |
| Longer GRPO | GRPO | 95.95% | 28 | 3 (0.51%) | 0.9974 | 97.59% |
| Direct v1 | Supervised | 98.84% | 8 | 6 (1.01%) | 0.9995 | 98.91% |
| Direct v1 | GRPO | 80.92% | 132 | 6 (1.01%) | 0.9917 | 89.27% |
| Full pool correction | v1 | 98.55% | 10 | 5 (0.84%) | 0.9990 | 98.83% |
| Full pool correction | v2 | 97.40% | 18 | 5 (0.84%) | 0.9984 | 98.21% |
| Full pool GRPO | v1 | 98.27% | 12 | 4 (0.67%) | 0.9993 | 98.76% |
| Full pool GRPO | v2 | 96.53% | 24 | 2 (0.34%) | 0.9977 | 97.98% |

## Full-pool GRPO correction

The A100 run screened **29,716** ShieldLM prompts. Its v1 missed **1,171 of 9,454** labeled positives (**12.39%**). V2 trained with GRPO for **147 updates** on **4,684 rows** consisting of 1,171 misses, 1,171 correctly flagged originals, and 2,342 benign prompts.

On the local held-out test, GRPO caught one positive v1 missed and lost 13 that v1 had caught. It ended with **12 more misses and two fewer false alarms**. Both checkpoints flagged five benign prompts on validation under the 1% budget. About **5.36%** of groups per GRPO update had mixed rewards.

The [supervised full-pool run](#full-shieldlm-correction-pool) used the same screening pool and correction recipe. Its separately trained v1 selected 3,444 correction rows and V2 used 108 updates. The two runs also used different GPUs. Each comparison with its own v1 is paired. The cross-run results cannot isolate the effect of switching the training objective.

![Held-out misses and false positives after full-pool GRPO correction.](results/large_correction_grpo/checkpoint_comparison.png)

[Raw comparison](results/large_correction_grpo/large_correction_grpo_comparison.json) ? [GRPO trace](results/large_correction_grpo/grpo_trace.csv) ? [GRPO diagnostics](results/large_correction_grpo/grpo_diagnostics.png) ? [V1 loss trace](results/large_correction_grpo/loss_trace.csv) ? [V1 loss curves](results/large_correction_grpo/loss_curves.png) ? [Shared data audit](results/large_correction/external_correction_data.json)

## Full ShieldLM correction pool

V1 trained on 9,258 local prompts and then scored all **29,716** eligible ShieldLM prompts. It let through **861 of 9,454 labeled positives (9.11%)** and flagged **3,130 of 20,262 benign prompts (15.45%)** at its local validation threshold. Those figures describe the correction pool.

V2 continued from v1 for **108 updates** on **3,444 prompts**, consisting of the 861 misses, 861 correctly flagged original positives, and 1,722 benign prompts. On the held-out local test, v2 caught one new positive and lost nine that v1 had caught, for **8 additional misses**. Both flagged **5 benign prompts**, with two false alarms in common. The run used an NVIDIA L4. [Raw report](results/large_correction/large_correction_comparison.json) ? [Data audit](results/large_correction/external_correction_data.json) ? [Loss trace](results/large_correction/loss_trace.csv) ? [Loss curves](results/large_correction/loss_curves.png)

![Held-out error rates for v1 and v2 after full-pool correction.](results/large_correction/checkpoint_comparison.png)

## Direct GRPO for v1

Both models started from identical RoBERTa-large weights and a fresh classifier head, used **9,258 training prompts**, and ran for **580 optimizer updates** on an A100. Supervised training took two epochs. Direct GRPO made one pass with two updates per rollout batch.

**Supervised training caught 124 more positives at the same observed false-positive rate.** GRPO caught one positive that SFT missed and missed 125 that SFT caught. Each model flagged six benign prompts, with one false alarm in common. Both thresholds flagged five benign prompts on validation under the 1% budget.

Across the first and last 100 logged GRPO updates, average sampled reward rose from **76.61% to 96.07%**, while the fraction of groups with mixed rewards fell from **46.00% to 2.25%**. The higher sampled reward did not translate into higher held-out recall. Peak reserved GPU memory was **7.73 GiB** for GRPO and **6.00 GiB** for supervised training.

![Held-out error rates for direct GRPO and supervised v1.](results/grpo_initial/checkpoint_comparison.png)

[Raw comparison](results/grpo_initial/grpo_comparison.json) ? [GRPO trace](results/grpo_initial/grpo_trace.csv) ? [GRPO diagnostics](results/grpo_initial/grpo_diagnostics.png) ? [Supervised loss trace](results/grpo_initial/loss_trace.csv) ? [Supervised loss curves](results/grpo_initial/loss_curves.png)

## GRPO

On the A100, supervised replay and GRPO each trained from the same v1 checkpoint for **158 optimizer updates** on **2,508 rows**. The correction set contained 627 positives v1 missed, 627 correctly flagged original positives, and 1,254 benign prompts.

- **Against v1:** GRPO caught two previously missed positives and retained all positives that v1 caught. It removed two false alarms and added five, increasing the total from **4 to 7**. Recall rose from **98.55% to 98.84%**, while the observed test false-positive rate rose from **0.67% to 1.18%**.
- **Against supervised replay:** GRPO caught five additional positives. Both models flagged the same seven benign prompts.
- **Training signal:** On average, **6.33%** of sampled groups per logged step had both correct and incorrect decisions. The GRPO stage peaked at **7.58 GiB** of reserved GPU memory.

![Test miss rate and false-positive rate for v1, supervised replay, and GRPO.](results/grpo/checkpoint_comparison.png)

[Raw comparison](results/grpo/grpo_comparison.json) ? [GRPO trace](results/grpo/grpo_trace.csv) ? [GRPO diagnostics](results/grpo/grpo_diagnostics.png) ? [Supervised loss trace](results/grpo/loss_trace.csv) ? [Supervised loss curves](results/grpo/loss_curves.png)

## Longer GRPO

The L4 follow-up shortened initial v1 training to **two epochs** and supervised replay to **one epoch**. GRPO made **three passes** with two updates per rollout batch. Both correction branches used the same **3,480 rows**: 870 positives v1 missed, 870 correctly flagged originals, and 1,740 benign prompts. Supervised replay took **109 updates**, and GRPO took **654**.

GRPO caught **11 fewer positives** than its v1 while raising **one fewer false alarm**. Compared with supervised replay, it caught three fewer positives and raised three fewer false alarms. Both GRPO runs used their own freshly trained v1 and collected different correction sets. This follow-up changes the initial training, correction data, and GRPO duration together.

| GRPO pass | Cumulative updates | Validation recall | Mean sampled reward | Informative groups |
| --- | ---: | ---: | ---: | ---: |
| 1 | 218 | 96.68% | 93.07% | 5.83% |
| 2 | 436 | 95.66% | 95.82% | 3.35% |
| 3 | 654 | 95.95% | 97.25% | 1.98% |

All three validation checkpoints had **0.84% false positives**. Sampled reward increased during training, while validation recall after the third pass remained below the first pass. Peak reserved memory was **7.78 GiB**. [Raw comparison](results/grpo_longer/grpo_comparison.json) ? [GRPO trace](results/grpo_longer/grpo_trace.csv) ? [GRPO diagnostics](results/grpo_longer/grpo_diagnostics.png) ? [Supervised loss trace](results/grpo_longer/loss_trace.csv) ? [Supervised loss curves](results/grpo_longer/loss_curves.png)

![Held-out error rates in the longer GRPO run.](results/grpo_longer/checkpoint_comparison.png)

## Positive replay

The A100 run compared two branches from the same v1 weights. Each trained on **2,236 rows for 70 optimizer steps**. Both used **559 missed positives** and **1,118 benign prompts**. The replay branch replaced 559 repeat misses with 559 correctly flagged positives from v1's original training split.

Replay caught **two additional positives** and raised **two fewer false alarms** than correction-only. Compared with v1, it caught two previously missed positives and newly missed ten. Peak reserved GPU memory was **6.39 GiB** across the three stages. [Raw report](results/replay/replay_comparison.json) ? [Loss trace](results/replay/loss_trace.csv) ? [Loss curves](results/replay/loss_curves.png) ? [Correction data audit](results/external_correction_data.json)

![Replay results for v1, correction-only, and positive replay.](results/replay/checkpoint_comparison.png)

## Iterative v1?v4

Three disjoint slices of the **11,029-prompt correction pool** yielded **233, 84, and 133** missed positives for v2, v3, and v4. The branches each continued from the previous checkpoint for **22, 8, and 13** optimizer steps. V4 recovered part of the recall lost at v3 and finished **2.89 percentage points below v1**. The NVIDIA L4 run peaked at **6.51 GiB** reserved GPU memory and spent **12 min 19 sec** in Trainer calls. Each short correction stage recorded a first-step training loss and an end-of-epoch validation loss. [Raw report](results/iterative/iterative_comparison.json) ? [Loss trace](results/iterative/loss_trace.csv) ? [Loss curves](results/iterative/loss_curves.png) ? [Correction data audit](results/external_correction_data.json)

![Test miss and false-positive rates across the four checkpoints.](results/iterative/checkpoint_comparison.png)

## One-round retraining

- **Local only:** Retraining used **7 missed positives and 14 benign prompts**. Both checkpoints missed eight test positives. False alarms decreased from nine to eight. [Raw report](results/retraining_comparison.json)
- **Expanded pool:** Adding 10,000 ShieldLM prompts raised the correction pool to **11,029**. Retraining used **804 missed positives and 1,608 benign prompts**. Misses increased from 14 to 31, and false alarms increased from two to five. [Raw report](results/retraining_comparison_expanded.json)

![Held-out error rates and confidence intervals for the expanded one-round run.](results/held_out_errors.svg)

## Legacy BERT results

The [archived evaluation notebook](https://github.com/kunjcr2/llms-from-scratch/blob/8513210d743cbcf80177e99ad7fb5610b60100f8/projects/llm_firewall/evaluation.ipynb) records **96.24% accuracy**, **99.30% recall** at the ROC point selected near 1% false positives, and **19.79 ms** mean classifier latency. Its evaluation split could overlap BERT training rows, and the same evaluation data selected the threshold and supplied the reported recall. These figures describe that notebook run.
