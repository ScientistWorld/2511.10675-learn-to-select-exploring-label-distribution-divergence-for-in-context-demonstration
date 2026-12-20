# Hardening results (hidden test unless noted)

## sst2_core (reference: seed 14, test accs by seed {'13': 91.66666666666667, '14': 91.66666666666667, '15': 91.66666666666667})

| run | SLM val acc | dev acc | test acc | test bal acc | test macro-F1 | var-only / ref-only correct | diff (pts) | sign-test p |
|---|---|---|---|---|---|---|---|---|
| sst2_alpha_dev |  | 100.00 | 91.67 | 92.86 | 91.61 | 0 / 0 | +0.00 | 1.000 |
| sst2_berttiny | 56.36 | 100.00 | 91.67 | 92.86 | 91.61 | 0 / 0 | +0.00 | 1.000 |
| sst2_deberta | 47.04 | 100.00 | 91.67 | 92.86 | 91.61 | 0 / 0 | +0.00 | 1.000 |
| sst2_ens3 |  | 100.00 | 91.67 | 92.86 | 91.61 | 0 / 0 | +0.00 | 1.000 |
| sst2_ref_s13 | 47.25 | 100.00 | 91.67 | 92.86 | 91.61 | 0 / 0 | +0.00 | 1.000 |
| sst2_ref_s14 | 52.96 | 100.00 | 91.67 | 92.86 | 91.61 | 0 / 0 | +0.00 | 1.000 |
| sst2_ref_s15 | 47.04 | 100.00 | 91.67 | 92.86 | 91.61 | 0 / 0 | +0.00 | 1.000 |
| sst2_rlarge | 52.67 | 100.00 | 91.67 | 92.86 | 91.61 | 0 / 0 | +0.00 | 1.000 |
| sst2_rule_slm_label |  | 100.00 | 91.67 | 92.86 | 91.61 | 0 / 0 | +0.00 | 1.000 |
| sst2_steer_ref |  | 100.00 | 91.67 | 92.86 | 91.61 | 0 / 0 | +0.00 | 1.000 |
| sst2_steer_rlarge |  | 95.83 | 87.50 | 87.86 | 87.30 | 0 / 1 | -4.17 | 1.000 |

Ablations / baselines / SLM alone (accuracy):

- baseline_random: test 87.50 / dev 100.00 (paired vs reference: {'n': 24, 'variant_only_correct': 1, 'reference_only_correct': 2, 'diff_points': -4.166666666666667, 'sign_test_p': 1.0})
- baseline_topk: test 91.67 / dev 100.00 (paired vs reference: {'n': 24, 'variant_only_correct': 0, 'reference_only_correct': 0, 'diff_points': 0.0, 'sign_test_p': 1.0})
- l2d_wo_sem: test 91.67 / dev 100.00 (paired vs reference: {'n': 24, 'variant_only_correct': 1, 'reference_only_correct': 1, 'diff_points': 0.0, 'sign_test_p': 1.0})
- SLM alone (argmax), by seed: s13: test 50.30 / dev 48.97, s14: test 49.92 / dev 50.92, s15: test 50.08 / dev 49.08
- topk_alpha1: test 91.67 / dev 100.00 (paired vs reference: {'n': 24, 'variant_only_correct': 0, 'reference_only_correct': 0, 'diff_points': 0.0, 'sign_test_p': 1.0})
- alpha sweep (dev accuracy): {'best_alpha': 0.5, 'dev_accuracy_by_alpha': {'0.0': 100.0, '0.5': 100.0, '1.0': 100.0}}

## sst5_core (reference: seed 14, test accs by seed {'13': 58.333333333333336, '14': 58.333333333333336, '15': 58.333333333333336})

| run | SLM val acc | dev acc | test acc | test bal acc | test macro-F1 | var-only / ref-only correct | diff (pts) | sign-test p |
|---|---|---|---|---|---|---|---|---|
| sst5_alpha_dev |  | 41.67 | 58.33 | 62.86 | 58.94 | 0 / 0 | +0.00 | 1.000 |
| sst5_ens3 |  | 41.67 | 58.33 | 62.86 | 58.94 | 0 / 0 | +0.00 | 1.000 |
| sst5_ref_s13 | 26.68 | 41.67 | 58.33 | 62.86 | 58.94 | 0 / 0 | +0.00 | 1.000 |
| sst5_ref_s14 | 26.62 | 41.67 | 58.33 | 62.86 | 58.94 | 0 / 0 | +0.00 | 1.000 |
| sst5_ref_s15 | 26.74 | 41.67 | 58.33 | 62.86 | 58.94 | 0 / 0 | +0.00 | 1.000 |
| sst5_steer_ref |  | 45.83 | 54.17 | 50.48 | 47.43 | 5 / 6 | -4.17 | 1.000 |
| sst5_rule_slm_label |  | 45.83 | 50.00 | 45.95 | 42.67 | 4 / 6 | -8.33 | 0.754 |

Ablations / baselines / SLM alone (accuracy):

- baseline_random: test 54.17 / dev 58.33 (paired vs reference: {'n': 24, 'variant_only_correct': 2, 'reference_only_correct': 3, 'diff_points': -4.166666666666667, 'sign_test_p': 1.0})
- baseline_topk: test 58.33 / dev 41.67 (paired vs reference: {'n': 24, 'variant_only_correct': 0, 'reference_only_correct': 0, 'diff_points': 0.0, 'sign_test_p': 1.0})
- l2d_wo_sem: test 50.00 / dev 41.67 (paired vs reference: {'n': 24, 'variant_only_correct': 3, 'reference_only_correct': 5, 'diff_points': -8.333333333333334, 'sign_test_p': 0.7265625})
- SLM alone (argmax), by seed: s13: test 23.08 / dev 25.34, s14: test 29.00 / dev 27.52, s15: test 23.08 / dev 25.34
- topk_alpha1: test 58.33 / dev 41.67 (paired vs reference: {'n': 24, 'variant_only_correct': 0, 'reference_only_correct': 0, 'diff_points': 0.0, 'sign_test_p': 1.0})
- alpha sweep (dev accuracy): {'best_alpha': 0.5, 'dev_accuracy_by_alpha': {'0.0': 41.666666666666664, '0.5': 41.666666666666664, '1.0': 41.666666666666664}}

