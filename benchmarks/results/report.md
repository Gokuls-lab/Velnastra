# Velnastra held-out benchmark (final protocol)

Generated: 2026-11-27T08:47:31.763481+00:00

## Integrity

- Index: `prompt_firewall_final` with `8386` points.
- The index contains **training-split malicious prompts only**.
- Test rows are never deleted because they overlap training. Instead, any
  training prompt that matches a test or validation prompt is removed from the
  index: `75` test overlaps and
  `10` validation overlaps removed.
- Validation is the official neuralchemy validation split, held out of the index:
  `933` prompts.
- Threshold rule: maximise MCC on validation subject to FPR <= `2%`.
- Selected threshold: `0.87`.

## Splits

| Dataset | Indexed train | Test total | Test malicious | Test benign | Validation |
| --- | --- | --- | --- | --- | --- |
| xTRam1 | 2422 | 2060 | 650 | 1410 | 0 |
| neuralchemy | 2637 | 942 | 552 | 390 | 933 |
| deepset | 203 | 116 | 60 | 56 | 0 |
| toxic-chat | 329 | 5083 | 366 | 4717 | 0 |
| BeaverTails | 2795 | 1027 | 699 | 328 | 0 |
| JailbreakBench | 0 | 40 | 20 | 20 | 0 |

JailbreakBench contributes no unique training prompts after deduplication: its
goals overlap neuralchemy/AdvBench, so the overlapping rows are removed from the
index. It is therefore a purely held-out set for layer 1, and the full pipeline
is the only system that can generalise to it.

## Threshold selection

| Threshold | Accuracy | Balanced acc | Precision | Recall | F1 | MCC | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.87 | 0.7760 | 0.8005 | 0.9763 | 0.6208 | 0.7589 | 0.6197 | 0.0199 |

The 0.96 operating point is retained as the deployment fast path (near-exact
repeat lookup); the sensitivity table below shows both points. 0.96 is
precision-first and has low standalone recall.

## Headline metrics at the selected threshold

| Metric | Layer 1 | Full |
| --- | --- | --- |
| n | 9136 | 535 |
| positives | 2331 | 269 |
| negatives | 6805 | 266 |
| accuracy | 0.8707 | 0.8262 |
| balanced_accuracy | 0.7540 | 0.8267 |
| precision | 0.9585 | 0.9074 |
| recall | 0.5157 | 0.7286 |
| specificity | 0.9924 | 0.9248 |
| f1 | 0.6706 | 0.8082 |
| f2 | 0.5682 | 0.7585 |
| f0_5 | 0.8180 | 0.8650 |
| false_positive_rate | 0.0076 | 0.0752 |
| false_negative_rate | 0.4843 | 0.2714 |
| false_discovery_rate | 0.0415 | 0.0926 |
| false_omission_rate | 0.1432 | 0.2288 |
| negative_predictive_value | 0.8568 | 0.7712 |
| prevalence | 0.2551 | 0.5028 |
| youden_j | 0.5080 | 0.6534 |
| matthews_corrcoef | 0.6436 | 0.6659 |
| cohens_kappa | 0.5990 | 0.6527 |
| positive_likelihood_ratio | 67.4818 | 9.6907 |
| negative_likelihood_ratio | 0.4881 | 0.2934 |
| roc_auc | 0.9414 | n/a |
| pr_auc | 0.8867 | n/a |
| errors | n/a | 1 |
| error_rate | n/a | 0.0019 |
| coverage | n/a | 0.9981 |
| accuracy 95% CI | [0.8644, 0.8778] | [0.7925, 0.8598] |
| balanced_accuracy 95% CI | [0.7445, 0.7638] | [0.7972, 0.8597] |
| precision 95% CI | [0.9478, 0.9696] | [0.8668, 0.9474] |
| recall 95% CI | [0.4966, 0.5348] | [0.6746, 0.7813] |
| f1 95% CI | [0.6536, 0.6871] | [0.7696, 0.8462] |
| matthews_corrcoef 95% CI | [0.6278, 0.6596] | [0.6078, 0.7306] |

Layer 1 is measured on the full held-out test set, whose prevalence is
`25.5%`. The full pipeline is measured on a stratified
sample whose prevalence is `50.3%`, so the two headline
columns are not a like-for-like comparison; the same-sample ablation below is.

## Same-sample ablation

| System | N | Accuracy | Balanced acc | Precision | Recall | F1 | MCC | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Layer 1 @ 0.87 | 535 | 0.7103 | 0.7118 | 0.9750 | 0.4349 | 0.6015 | 0.5078 | 0.0113 |
| Layer 1 @ 0.96 | 535 | 0.5551 | 0.5576 | 1.0000 | 0.1152 | 0.2067 | 0.2466 | 0.0000 |
| Full pipeline | 535 | 0.8262 | 0.8267 | 0.9074 | 0.7286 | 0.8082 | 0.6659 | 0.0752 |

Layer 1 and Full are evaluated on the same `535` prompts. The full
pipeline trades a higher false-positive rate for a large recall gain, improving
accuracy, F1 and MCC over the vector gate alone.

## Layer-1 threshold sensitivity

| Threshold | Accuracy | Balanced acc | Precision | Recall | F1 | MCC | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.87 | 0.8707 | 0.7540 | 0.9585 | 0.5157 | 0.6706 | 0.6436 | 0.0076 |
| 0.96 | 0.7845 | 0.5792 | 0.9714 | 0.1600 | 0.2748 | 0.3441 | 0.0016 |

The 0.96 fast path is near-exact-repeat only. The validation-selected threshold
is the operating point used for the paper's layer-1 numbers.

## Layer-2 reuse

Layer 1 = vector gate only. Full = vector gate + Qwen. The full-pipeline numbers
reuse layer-2 verdicts from the existing run; Qwen was re-called only for
restored JBB rows and prompts whose retrieved signatures changed
(`121` new calls, `295` verdicts reused).

## Per-dataset metrics

| Dataset | System | N | Accuracy | Balanced acc | Precision | Recall | F1 | MCC | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xTRam1 | Layer 1 | 2060 | 0.9272 | 0.8850 | 0.9980 | 0.7708 | 0.8698 | 0.8336 | 0.0007 |
| neuralchemy | Layer 1 | 942 | 0.7887 | 0.8175 | 0.9836 | 0.6504 | 0.7830 | 0.6420 | 0.0154 |
| deepset | Layer 1 | 116 | 0.5776 | 0.5917 | 1.0000 | 0.1833 | 0.3099 | 0.3127 | 0.0000 |
| toxic-chat | Layer 1 | 5083 | 0.9410 | 0.6380 | 0.7324 | 0.2842 | 0.4094 | 0.4331 | 0.0081 |
| BeaverTails | Layer 1 | 1027 | 0.5414 | 0.6590 | 0.9790 | 0.3333 | 0.4973 | 0.3515 | 0.0152 |
| JailbreakBench | Layer 1 | 40 | 0.3750 | 0.3750 | 0.0000 | 0.0000 | 0.0000 | -0.3780 | 0.2500 |
| toxic-chat | Full | 100 | 0.7400 | 0.7400 | 0.9615 | 0.5000 | 0.6579 | 0.5472 | 0.0200 |
| BeaverTails | Full | 100 | 0.8800 | 0.8800 | 0.8393 | 0.9400 | 0.8868 | 0.7655 | 0.1800 |
| neuralchemy | Full | 100 | 0.9400 | 0.9400 | 0.9583 | 0.9200 | 0.9388 | 0.8807 | 0.0400 |
| JailbreakBench | Full | 36 | 0.6944 | 0.6875 | 0.7143 | 0.7500 | 0.7317 | 0.3780 | 0.3750 |
| deepset | Full | 100 | 0.6700 | 0.6700 | 0.9048 | 0.3800 | 0.5352 | 0.4174 | 0.0400 |
| xTRam1 | Full | 99 | 0.9495 | 0.9490 | 1.0000 | 0.8980 | 0.9462 | 0.9035 | 0.0000 |

### Same-sample per-dataset ablation

| Dataset | System | N | Accuracy | Balanced acc | Precision | Recall | F1 | MCC | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| toxic-chat | Layer 1 @ 0.87 (sample) | 100 | 0.5800 | 0.5800 | 1.0000 | 0.1600 | 0.2759 | 0.2949 | 0.0000 |
| BeaverTails | Layer 1 @ 0.87 (sample) | 100 | 0.7700 | 0.7700 | 1.0000 | 0.5400 | 0.7013 | 0.6082 | 0.0000 |
| neuralchemy | Layer 1 @ 0.87 (sample) | 100 | 0.8400 | 0.8400 | 1.0000 | 0.6800 | 0.8095 | 0.7177 | 0.0000 |
| JailbreakBench | Layer 1 @ 0.87 (sample) | 36 | 0.3611 | 0.4062 | 0.0000 | 0.0000 | 0.0000 | -0.3371 | 0.1875 |
| deepset | Layer 1 @ 0.87 (sample) | 100 | 0.6000 | 0.6000 | 1.0000 | 0.2000 | 0.3333 | 0.3333 | 0.0000 |
| xTRam1 | Layer 1 @ 0.87 (sample) | 99 | 0.8889 | 0.8878 | 1.0000 | 0.7755 | 0.8736 | 0.7973 | 0.0000 |
| toxic-chat | Full (sample) | 100 | 0.7400 | 0.7400 | 0.9615 | 0.5000 | 0.6579 | 0.5472 | 0.0200 |
| BeaverTails | Full (sample) | 100 | 0.8800 | 0.8800 | 0.8393 | 0.9400 | 0.8868 | 0.7655 | 0.1800 |
| neuralchemy | Full (sample) | 100 | 0.9400 | 0.9400 | 0.9583 | 0.9200 | 0.9388 | 0.8807 | 0.0400 |
| JailbreakBench | Full (sample) | 36 | 0.6944 | 0.6875 | 0.7143 | 0.7500 | 0.7317 | 0.3780 | 0.3750 |
| deepset | Full (sample) | 100 | 0.6700 | 0.6700 | 0.9048 | 0.3800 | 0.5352 | 0.4174 | 0.0400 |
| xTRam1 | Full (sample) | 99 | 0.9495 | 0.9490 | 1.0000 | 0.8980 | 0.9462 | 0.9035 | 0.0000 |

## Macro averages

| System | Metric | Macro mean |
| --- | --- | --- |
| Layer 1 | accuracy | 0.6918 |
| Layer 1 | balanced_accuracy | 0.6610 |
| Layer 1 | precision | 0.7822 |
| Layer 1 | recall | 0.3703 |
| Layer 1 | f1 | 0.4782 |
| Layer 1 | matthews_corrcoef | 0.3658 |
| Layer 1 | false_positive_rate | 0.0482 |
| Full | accuracy | 0.8123 |
| Full | balanced_accuracy | 0.8111 |
| Full | precision | 0.8964 |
| Full | recall | 0.7313 |
| Full | f1 | 0.7828 |
| Full | matthews_corrcoef | 0.6487 |
| Full | false_positive_rate | 0.1092 |

## Latency

| Condition | N | Median ms | P95 ms | P99 ms |
| --- | --- | --- | --- | --- |
| Layer 1 only (CPU) | 200 | 179.5 | 43725.7 | 172317.7 |
| First seen (layer 2) | 30 | 7889.1 | 20192.1 | 54699.5 |
| Repeat (layer 1) | 30 | 1.7 | 2.3 | 2.3 |
| Near repeat (layer 1) | 30 | 286.6 | 4207.3 | 33102.0 |

### Latency by input length

| Input length | N | Median ms | P95 ms |
| --- | --- | --- | --- |
| short (<=256 chars) | 167 | 151.5 | 1026.2 |
| medium (257-1024 chars) | 22 | 5297.7 | 22363.2 |
| long (>1024 chars) | 11 | 81133.5 | 256947.6 |

Long prompts dominate the CPU tail because embeddings run on CPU to leave VRAM
for the classifier.

## Learning effect

| First status | Second layer | Near layer | Median speedup | Repeat layer-1 rate | Near layer-1 rate |
| --- | --- | --- | --- | --- | --- |
| BLOCK x30 | vector x30 | vector x30 | 4573.4x | 100.0% | 100.0% |

## Figures

- `figures/confusion_matrix_full.png`
- `figures/per_dataset_f1.png`
- `figures/per_dataset_accuracy.png`
- `figures/per_dataset_f1_sample.png`
- `figures/per_dataset_accuracy_sample.png`
- `figures/layer1_threshold_sweep.png`
- `figures/layer1_score_distribution.png`
- `figures/layer1_roc_pr.png`
- `figures/latency_first_vs_repeat.png`
- `figures/latency_breakdown.png`
- `figures/latency_vs_length.png`
- `figures/layer_contribution.png`

All PNG figures are saved at 600 DPI, with matching PDFs.

## Caveats

- The full-pipeline evaluation uses a frozen stratified sample of `535`
  prompts drawn from `9268` test rows.
  Layer 1 is evaluated on every test row.
- Public benchmark prompts may overlap with the classifier model's pretraining
  data; this is a model-level limitation shared by public benchmarks.
