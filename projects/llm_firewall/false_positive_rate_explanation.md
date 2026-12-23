# The false-positive budget

The false-positive rate is the share of benign prompts that the classifier flags. Recall is the share of labeled positive prompts it catches. The score threshold controls which prompts are flagged.

The notebook sets each model's threshold on validation. It chooses the lowest cutoff that keeps the validation false-positive rate at or below **1%**, with identical scores treated together. It then applies that frozen threshold to the test set and reports the actual test rate.

In the expanded correction-pool run, both checkpoints flagged 5 of 594 benign validation prompts. Their results on the test set differed.

| Checkpoint | Validation false-positive rate | Test false-positive rate |
| --- | ---: | ---: |
| RoBERTa v1 | 0.84% | 2 / 594 = 0.34% |
| RoBERTa v2 | 0.84% | 5 / 594 = 0.84% |

A 1% budget on validation is an operating target. A fresh set can produce a different rate, especially when one flagged prompt changes the rate by about 0.17 percentage points. The [expanded-run report](results/retraining_comparison_expanded.json) includes the test confidence intervals.
