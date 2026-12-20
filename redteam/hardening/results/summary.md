# Hardening results (hidden test unless noted)

## sst2_core (reference: seed 13, test accs by seed {'13': 96.21087314662273, '14': 96.21087314662273, '15': 96.04612850082373})

| run | SLM val acc | dev acc | test acc | test bal acc | test macro-F1 | var-only / ref-only correct | diff (pts) | sign-test p |
|---|---|---|---|---|---|---|---|---|
| sst2_steer_rlarge |  | 95.64 | 96.60 | 96.60 | 96.60 | 31 / 24 | +0.38 | 0.419 |
| sst2_ref_s13 | 92.56 | 93.92 | 96.21 | 96.21 | 96.21 | 0 / 0 | +0.00 | 1.000 |
| sst2_ref_s14 | 92.05 | 94.72 | 96.21 | 96.21 | 96.21 | 13 / 13 | +0.00 | 1.000 |
| sst2_steer_ref |  | 93.92 | 96.21 | 96.21 | 96.21 | 17 / 17 | +0.00 | 1.000 |
| sst2_rule_slm_label |  | 93.58 | 96.16 | 96.16 | 96.16 | 6 / 7 | -0.05 | 1.000 |
| sst2_alpha_dev |  | 94.61 | 96.10 | 96.10 | 96.10 | 1 / 3 | -0.11 | 0.625 |
| sst2_ens3 |  | 94.72 | 96.10 | 96.10 | 96.10 | 11 / 13 | -0.11 | 0.839 |
| sst2_fullslm | 100.00 | 94.38 | 96.05 | 96.05 | 96.05 | 11 / 14 | -0.16 | 0.690 |
| sst2_ref_s15 | 92.49 | 94.95 | 96.05 | 96.05 | 96.05 | 11 / 14 | -0.16 | 0.690 |
| sst2_rlarge | 94.51 | 95.53 | 96.05 | 96.05 | 96.05 | 18 / 21 | -0.16 | 0.749 |
| sst2_deberta | 93.57 | 94.72 | 95.88 | 95.88 | 95.88 | 19 / 25 | -0.33 | 0.451 |
| sst2_berttiny | 70.30 | 93.92 | 94.78 | 94.78 | 94.78 | 19 / 45 | -1.43 | 0.002 |
| sst2_0p1ep | 55.35 | 93.81 | 94.73 | 94.73 | 94.73 | 18 / 45 | -1.48 | 0.001 |

Ablations / baselines / SLM alone (accuracy):

- baseline_random: test 94.73 / dev 94.15 (paired vs reference: {'n': 1821, 'variant_only_correct': 35, 'reference_only_correct': 62, 'diff_points': -1.4827018121911038, 'sign_test_p': 0.007959455422446682})
- baseline_topk: test 94.73 / dev 93.92 (paired vs reference: {'n': 1821, 'variant_only_correct': 18, 'reference_only_correct': 45, 'diff_points': -1.4827018121911038, 'sign_test_p': 0.0008980471786680215})
- l2d_wo_sem: test 96.16 / dev 93.92 (paired vs reference: {'n': 1821, 'variant_only_correct': 14, 'reference_only_correct': 15, 'diff_points': -0.054914881933003847, 'sign_test_p': 1.0})
- SLM alone (argmax), by seed: s13: test 94.89 / dev 92.09, s14: test 94.12 / dev 92.66, s15: test 94.45 / dev 93.46
- topk_alpha1: test 94.73 / dev 93.92 (paired vs reference: {'n': 1821, 'variant_only_correct': 18, 'reference_only_correct': 45, 'diff_points': -1.4827018121911038, 'sign_test_p': 0.0008980471786680215})
- alpha sweep (dev accuracy): {'best_alpha': 0.8, 'dev_accuracy_by_alpha': {'0.0': 93.92201834862385, '0.2': 94.15137614678899, '0.3': 93.80733944954129, '0.4': 93.92201834862385, '0.5': 93.92201834862385, '0.6': 94.26605504587155, '0.7': 94.4954128440367, '0.8': 94.61009174311927, '1.0': 93.92201834862385}}

## sst5_core (reference: seed 13, test accs by seed {'13': 51.085972850678736, '14': 52.036199095022624, '15': 50.90497737556561})

| run | SLM val acc | dev acc | test acc | test bal acc | test macro-F1 | var-only / ref-only correct | diff (pts) | sign-test p |
|---|---|---|---|---|---|---|---|---|
| sst5_steer_rlarge |  | 54.50 | 59.32 | 57.36 | 56.81 | 416 / 234 | +8.24 | 0.000 |
| sst5_steer_ref |  | 52.59 | 57.47 | 55.59 | 55.03 | 371 / 230 | +6.38 | 0.000 |
| sst5_rule_slm_label |  | 53.59 | 57.15 | 55.21 | 54.33 | 381 / 247 | +6.06 | 0.000 |
| sst5_fullslm | 100.00 | 49.59 | 52.76 | 53.75 | 50.79 | 263 / 226 | +1.67 | 0.103 |
| sst5_ens3 |  | 49.95 | 52.04 | 53.48 | 50.46 | 202 / 181 | +0.95 | 0.307 |
| sst5_ref_s14 | 54.71 | 47.32 | 52.04 | 53.51 | 50.07 | 235 / 214 | +0.95 | 0.345 |
| sst5_deberta | 56.52 | 47.87 | 51.86 | 53.32 | 50.27 | 275 / 258 | +0.77 | 0.488 |
| sst5_rlarge | 57.17 | 46.87 | 51.54 | 52.92 | 49.85 | 272 / 262 | +0.45 | 0.697 |
| sst5_ref_s13 | 55.82 | 46.96 | 51.09 | 52.39 | 49.32 | 0 / 0 | +0.00 | 1.000 |
| sst5_alpha_dev |  | 47.32 | 51.00 | 52.29 | 49.35 | 205 / 207 | -0.09 | 0.961 |
| sst5_ref_s15 | 54.13 | 45.87 | 50.90 | 52.57 | 49.24 | 228 / 232 | -0.18 | 0.889 |
| sst5_0p1ep | 26.68 | 42.05 | 46.20 | 48.80 | 44.61 | 264 / 372 | -4.89 | 0.000 |

Ablations / baselines / SLM alone (accuracy):

- baseline_random: test 45.61 / dev 43.51 (paired vs reference: {'n': 2210, 'variant_only_correct': 294, 'reference_only_correct': 415, 'diff_points': -5.475113122171946, 'sign_test_p': 6.271282184378834e-06})
- baseline_topk: test 46.29 / dev 42.14 (paired vs reference: {'n': 2210, 'variant_only_correct': 266, 'reference_only_correct': 372, 'diff_points': -4.796380090497737, 'sign_test_p': 3.1010308077483124e-05})
- l2d_wo_sem: test 51.00 / dev 47.32 (paired vs reference: {'n': 2210, 'variant_only_correct': 205, 'reference_only_correct': 207, 'diff_points': -0.09049773755656108, 'sign_test_p': 0.9607148943422946})
- SLM alone (argmax), by seed: s13: test 57.29 / dev 52.86, s14: test 57.19 / dev 53.95, s15: test 56.97 / dev 52.77
- topk_alpha1: test 46.29 / dev 42.14 (paired vs reference: {'n': 2210, 'variant_only_correct': 266, 'reference_only_correct': 372, 'diff_points': -4.796380090497737, 'sign_test_p': 3.1010308077483124e-05})
- alpha sweep (dev accuracy): {'best_alpha': 0.0, 'dev_accuracy_by_alpha': {'0.0': 47.32061762034514, '0.2': 45.594913714804726, '0.3': 45.86739327883742, '0.4': 46.13987284287012, '0.5': 46.95731153496821, '0.6': 45.95821980018165, '0.7': 47.229791099000906, '0.8': 46.68483197093551, '1.0': 42.143505903723884}}

