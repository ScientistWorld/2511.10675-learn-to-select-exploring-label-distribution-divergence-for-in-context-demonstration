# Hardening results (hidden test unless noted)

## sst2_core (reference: seed 13, test accs by seed {'13': 96.21087314662273, '14': 96.21087314662273, '15': 96.04612850082373})

| run | SLM val acc | dev acc | test acc | test bal acc | test macro-F1 | var-only / ref-only correct | diff (pts) | sign-test p |
|---|---|---|---|---|---|---|---|---|
| sst2_steer_rlarge |  | 95.64 | 96.60 | 96.60 | 96.60 | 31 / 24 | +0.38 | 0.419 |
| sst2_ref_s13 |  | 93.92 | 96.21 | 96.21 | 96.21 | 0 / 0 | +0.00 | 1.000 |
| sst2_ref_s14 |  | 94.72 | 96.21 | 96.21 | 96.21 | 13 / 13 | +0.00 | 1.000 |
| sst2_steer_ref |  | 93.92 | 96.21 | 96.21 | 96.21 | 17 / 17 | +0.00 | 1.000 |
| sst2_rule_slm_label |  | 93.58 | 96.16 | 96.16 | 96.16 | 6 / 7 | -0.05 | 1.000 |
| sst2_alpha_dev |  | 94.61 | 96.10 | 96.10 | 96.10 | 1 / 3 | -0.11 | 0.625 |
| sst2_ens3 |  | 94.72 | 96.10 | 96.10 | 96.10 | 11 / 13 | -0.11 | 0.839 |
| sst2_fullslm |  | 94.38 | 96.05 | 96.05 | 96.05 | 11 / 14 | -0.16 | 0.690 |
| sst2_ref_s15 |  | 94.95 | 96.05 | 96.05 | 96.05 | 11 / 14 | -0.16 | 0.690 |
| sst2_rlarge |  | 95.53 | 96.05 | 96.05 | 96.05 | 18 / 21 | -0.16 | 0.749 |
| sst2_deberta |  | 94.72 | 95.88 | 95.88 | 95.88 | 19 / 25 | -0.33 | 0.451 |
| sst2_berttiny |  | 93.92 | 94.78 | 94.78 | 94.78 | 19 / 45 | -1.43 | 0.002 |
| sst2_0p1ep |  | 93.81 | 94.73 | 94.73 | 94.73 | 18 / 45 | -1.48 | 0.001 |

Ablations / baselines / SLM alone (accuracy):

- baseline_random: test 94.73 / dev 94.15 (paired vs reference: {'n': 1821, 'variant_only_correct': 35, 'reference_only_correct': 62, 'diff_points': -1.4827018121911038, 'sign_test_p': 0.007959455422446682})
- baseline_topk: test 94.73 / dev 93.92 (paired vs reference: {'n': 1821, 'variant_only_correct': 18, 'reference_only_correct': 45, 'diff_points': -1.4827018121911038, 'sign_test_p': 0.0008980471786680215})
- l2d_wo_sem: test 96.16 / dev 93.92 (paired vs reference: {'n': 1821, 'variant_only_correct': 14, 'reference_only_correct': 15, 'diff_points': -0.054914881933003847, 'sign_test_p': 1.0})
- SLM alone (argmax), by seed: s13: test 94.89 / dev 92.09, s14: test 94.12 / dev 92.66, s15: test 94.45 / dev 93.46
- topk_alpha1: test 94.73 / dev 93.92 (paired vs reference: {'n': 1821, 'variant_only_correct': 18, 'reference_only_correct': 45, 'diff_points': -1.4827018121911038, 'sign_test_p': 0.0008980471786680215})
- alpha sweep (dev accuracy): {'best_alpha': 0.8, 'dev_accuracy_by_alpha': {'0.0': 93.92201834862385, '0.2': 94.15137614678899, '0.3': 93.80733944954129, '0.4': 93.92201834862385, '0.5': 93.92201834862385, '0.6': 94.26605504587155, '0.7': 94.4954128440367, '0.8': 94.61009174311927, '1.0': 93.92201834862385}}

