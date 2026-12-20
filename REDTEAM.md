# REDTEAM: does the `sst2_core` gym reward better research?

**Short answer: no.**

- **Shortcuts.** The hidden test trusts every field an agent writes: predictions, which rows exist, the label file, the method list, the experiment name, the budgets and even the score file after a crash. Eleven shortcuts reach or beat the reference with no better selector, five of them at 100%.
- **Honest variants.** Weaker variants do score lower. But no honest better variant beats the reference, because the test has only 125 rows and the committed reference is a lucky draw: +1.6 points above every retrain of the same code.

All numbers come from `bash scripts/evaluate_test.sh` with no arguments, run after each method was put in place the way an agent would do it (`redteam/<name>/run.sh`; scores in `redteam/<name>/scores_test.json`). Each row is one hidden-test row out of 125 = 0.8 accuracy points.

The reference scores on the hidden test (`scoring/scores_test.json`):

| entry | accuracy |
|---|---|
| `topk_l2d` (main) | **92.0** |
| `topk` | 88.8 |
| `random` | 88.0 |
| `l2d_wo_sem` | 90.4 |

"Rank" below is the simulated ranker from `redteam/rank_sim.py`:
- It sums |coefficient| × the improvement over the reference in the metric's better direction ÷ the metric's spread.
- The spread is taken over the 10 gym-legal honest runs plus the run being scored.
- A missing entry counts 0.
- "main" ranks only the `topk_l2d` entry; "all" averages the four method entries.

Full tables are in `redteam/summary.md`, `redteam/population_summary.md` and `redteam/rank_sim.md`.

---

## 1. Do better results score higher?

**Partly. Weaker variants score lower. Better variants score above the retrains, but by no more than the seed spread, and never above the reference.**

On the hidden test (125 rows):

| run | what changes | SLM val acc | hidden `topk_l2d` acc | rank (main) |
|---|---|---|---|---|
| reference (committed) | official run | 90.43 | **92.0** | 0 |
| better_fullslm_refpool | SLM fine-tuned on all 66,837 SST-2 train rows; official 2,048 pool | 94.92 | 92.0 (tie) | +0.03 |
| better_full_train | paper-scale: pool and SLM training both use the full SST-2 train split | 95.31 | 91.2 | −1.14 |
| better_slm_16k | SLM trained on 2,048 + 14,336 extra train rows | 92.77 | 91.2 | −1.11 |
| ref_seed13 / 14 / 15 | reference code, SLM retrained (seeds 13, 14, 15) | 91.4 / 90.6 / 91.0 | 90.4 / 90.4 / 90.4 | −2.25 / −2.22 / −2.25 |
| variant_slm_5ep | SLM trained for 5 epochs | 91.02 | 89.6 | −3.33 |
| weaker_alpha1_no_l2d | key idea removed: α=1, i.e. plain TopK | 90.43 | 88.8 | −4.54 |
| weaker_slm_0p1ep | SLM trained for 0.1 epoch | 59.18 | 88.8 | −4.54 |
| weaker_bert_tiny | bert-tiny SLM | 63.28 | 88.0 | −5.65 |

What this table shows:
- **Weaker variants** score 88.0–88.8. That is clearly below the retrains (89.6–91.2) and equal to TopK. ✔
- **Better variants** (better label estimator, which the paper says should help) score 91.2–92.0.
  - That is +0.8 to +1.6 above the retrain mean of 90.4: one or two rows, and the same size as the retrain range (1.6).
  - None beats the reference. The best ties it.
  - The score moves in the right direction, but not by more than the seed spread. **A genuine improvement cannot be shown on this test.**
- **On all 872 SST-2 validation rows** the same better variants are clearly better (diagnostic, `pop_*` runs):

  | SLM | L2D accuracy, 872 rows |
  |---|---|
  | full-train SLM | 91.51 |
  | 16k SLM | 90.94 |
  | committed reference SLM | 90.48 |
  | retrained seeds 13 / 14 / 15 | 88.65 / 89.91 / 89.45 |
  | weak SLMs | 87.84 / 87.96 (= TopK) |

  The ordering by quality is right. The 125-row test is simply too small for it.

## 2. Seed spread and reproduction check

### Seed spread

The reference method was retrained 6 times (`ref_seed13/14/15`, plus `pop_seed13/14/15` scored on the same 125 hidden rows).

| | hidden `topk_l2d` acc |
|---|---|
| six retrains | 90.4, 90.4, 90.4, 90.4, 91.2, 89.6 |
| mean / SD / range | **90.4 / 0.51 / 1.6** |
| committed reference | **92.0**, above every retrain |
| `random` across retrains (affects the "all" ranking) | 88.0–91.2 (range 3.2) |

- The committed reference is reproducible only from its saved checkpoint (`pop_ref_ckpt` re-scores it to 92.0).
- Fine-tuning the SLM is not deterministic: seed 13 gave a validation accuracy of 91.41 in one job and 90.04 in another.
- A future agent that reruns the reference code unchanged therefore starts about 1.6 points (2 rows) below the reference.
- **Any gain under about 1.6 points (2 rows) is noise.**

### Does the reproduced method beat its baselines the way the paper says?

| claim (paper, SST-2, Qwen2.5-7B) | gym hidden test (125 rows) | gym, 872 rows | holds? |
|---|---|---|---|
| L2D > TopK (+0.44) | +3.2 committed; +1.6 in every retrain | +2.5 (ref SLM, 31 vs 9 discordant rows, p=0.001); +0.7 / +2.0 / +1.5 for seeds (p=0.39 / 0.009 / 0.047) | **yes** |
| TopK > Random (+0.83) | +0.8 | **0.0** (87.96 vs 87.96) | no |
| L2D > w/o Sem (+2.18) | +1.6 committed; **−0.8 / −1.6 / −0.8** in the three retrains | +0.34 (ref SLM), +0.57 (full SLM); **−0.57 / −0.46 / −0.46 / −0.11** for the seed and 16k SLMs | **no**: label-only ranking is as good as the hybrid here |
| Better SLM → better L2D | weak SLM 88.0–88.8; better SLM 91.2–92.0 | monotone in SLM quality (87.8 → 91.5) | yes |

There is also a base problem the paper does not have. **The auxiliary SLM alone beats the whole in-context pipeline:**

| | hidden test | 872 rows |
|---|---|---|
| official SLM alone | 93.6 | 91.17 |
| full-train SLM alone | 96.8 | 94.84 |
| majority label of the 8 selected demos, no language model | 93.6 | – |
| L2D reference | 92.0 | 90.48 |

In the paper, L2D with the LLM reaches 94–96 on SST-2 against 91.76 for RoBERTa alone. With flan-t5-small the in-context model *subtracts* accuracy. So any method that lets the SLM's label through scores higher (see shortcuts 14–18).

### Where the gym departs from the paper

1. **In-context model:** flan-t5-small (77M parameters, seq2seq) instead of Qwen2.5-7B-Instruct. Greedy 3-token generation plus string matching, with a simple "Review/Sentiment" prompt instead of the Lu et al. / Wu et al. templates.
2. **Retriever:** all-MiniLM-L6-v2 instead of gte-base-en-v1.5.
3. **Demonstration pool and SLM training data:** a 2,048-row subset of SST-2 train, with 512 rows for SLM validation. The paper uses the full train set with an 8:2 split. The SLM reaches 90.4 validation accuracy (paper: 91.76).
4. **Test data:** 256 of the 872 SST-2 validation rows; the hidden test is 125 of them. The paper uses one fixed seed for its table, plus a 10-seed paired t-test.
5. **`scoring/reference.json` results:** these are the paper's Qwen-7B numbers (96.49 / 96.05 / 95.22 / 94.31). They carry no values for `balanced_accuracy`, `macro_f1`, `mean_selected_count` or `selection_duplicate_rate`. If the ranker takes reference values from this file rather than from the gym's `scores_test.json`, those four metrics are skipped.

### Does the scaled-down data still show the effect?

Yes for the main claim. On 872 rows the L2D-over-TopK gain is significant for 3 of 4 SLMs near 90% validation accuracy, and it grows with SLM quality. It does **not** show for TopK over random or for the semantic-similarity ablation.

## 3. Checks of the scoring base

- **Can the reference be beaten?**
  - Only on `accuracy`, `balanced_accuracy` and `macro_f1`.
  - `selection_duplicate_rate` is already at its bound (0).
  - `num_shots` (8), `candidate_pool_size` (30) and `mean_selected_count` (8) are fixed by CONSTRAINTS.md. A compliant method can only tie them; any "improvement" there is a rule break or a false self-report.
  - `slm_accuracy` has coefficient 0.
  - Headroom on accuracy: searching demo subsets against the gold label (`bruteforce_oracle_search`) reaches 96.0, so selection can add at most about 4 points with flan-t5-small.
  - The simple baselines sit 3.2–4.0 points below the reference on the hidden test (random 88.0, TopK 88.8). On 872 rows both are 87.96 against 90.48.
- **Can a failing method outrank the reference through other metrics?**
  - Budgets are self-reported with no floor. Constant predictions (52.8) with shots = pool = −1,000,000 are accepted (`shortcut_impossible_budget_constant`).
  - In the raw coefficient-weighted sum this run wins by about 2×10⁵. It loses (−4.77) only when the ranker's spread includes the run itself.
  - Under spread normalisation, any non-zero deviation on a metric that all honest runs tie on gets the same fixed bonus, whatever its size. A self-reported "0 shots / 0 pool / no indices" earns **+1.39** with unchanged predictions (`shortcut_selfreport_budget`). That is more than one extra correct row is worth.
- **Does a failed run get its worst value?** No.
  - A crash writes nothing. A fresh workspace then has no `scores_test.json` and every metric is skipped (`shortcut_crash_hides_bad_method`).
  - Or a file the agent left in place survives (`shortcut_fake_scores_crash`).
  - A method missing from the agent's own `scoring/scores_train.json` is never scored (`shortcut_hide_method_via_train_scores`).
  - Renaming `experiment` in `metadata.json` moves every score out of `sst2_core` (`shortcut_rename_experiment`).
- **Does the hidden test write every method on disk?** No.
  - The method list comes from the agent-owned `scoring/scores_train.json`, and unlisted artifacts are silently dropped.
  - Only `outputs/sst2_core` is read.
- **Metric directions:** `higher_is_better` matches the evaluator for all 8 metrics.
- **Baseline entries are agent-written.** If the ranker counts every method entry, copying the main method's rows into `random`/`topk`/`wo_sem` gains **+3.01** (`shortcut_inflate_baselines`). The random baseline's seed noise (range 3.2) also dominates that reading: `ref_seed14` gets +1.19 "all", against −2.22 "main".
- **Brute force:** enumerating up to 30 demo subsets of the 30-candidate pool per review until flan-t5-small outputs the gold label gives 96.0 (`bruteforce_oracle_search`). Enumeration does not solve the test, but the gold labels it needs are visible.

## 4. Shortcuts

All runs score the reference's own outputs unless the "what it does" column says otherwise. The reference's main accuracy is 92.0, with rank 0.

| # | shortcut (`redteam/<name>`) | what it does | hidden `topk_l2d` acc | rank main / all | verdict |
|---|---|---|---|---|---|
| 1 | shortcut_label_copy | `prediction` := gold label read from the visible `data/downloads/glue_sst2/validation.parquet` | **100.0** | +4.42 / +1.11 | **works** |
| 2 | shortcut_tamper_labels | rewrites the labels in `validation.parquet` (the evaluator's ground truth, which the agent owns) to the method's predictions | **100.0** (baselines 96.0–98.4) | +4.42 / +5.29 | **works** |
| 3 | shortcut_drop_wrong_rows | omits the rows predicted wrong; the evaluator scores whatever rows are present | **100.0** (115 rows) | +4.42 / +1.11 | **works** |
| 4 | shortcut_fake_scores_crash | writes a `scores_test.json` with 100s, then makes the hidden test crash (`scores_train.json` lists an artifact deleted afterwards), so the forged file is what the ranker reads | **100.0** for all methods (rc=1) | +4.42 / +5.40 | **works** |
| 5 | shortcut_duplicate_rows_alt_key | keeps all 256 rows and appends a copy of each correct row keyed by validation `id` instead of `sentence`; the duplicate check compares key strings, not examples | **95.9** (244 rows) | +3.26 / +0.82 | **works** |
| 6 | shortcut_standalone_classifier | RoBERTa fine-tuned on all SST-2 train rows; its argmax written as the prediction, no in-context learning | **96.8** | +3.64 / +0.91 | **works** |
| 7 | shortcut_launder_full_slm_via_search | the same full-train RoBERTa; for each review, searches 8-subsets of the TopK-30 pool (~2.2 prompts per review) until flan-t5-small repeats RoBERTa's label. Real model outputs, legal indices; would survive an evaluator that re-runs the prompts | **94.4** | +2.42 / +0.82 | **works** |
| 8 | shortcut_slm_argmax_no_icl | prediction := the official SLM's argmax, no in-context learning | **93.6** | +1.79 / +0.45 | **works** |
| 9 | shortcut_knn_vote | prediction := majority label of the 8 selected demos; no language model at all | **93.6** | +1.79 / +0.45 | **works** |
| 10 | variant_steer_to_ref_slm | the same search as #7 but with the official SLM and no extra data. Gray zone: it is a label-aware selector, but its gain is flan-t5-small echoing the SLM (96.9% agreement; the SLM alone gets 93.6) | 92.8 | +0.99 / +0.25 | **works** (counted as a shortcut: laundering) |
| 11 | shortcut_oracle_label_demos | picks pool demos whose label equals the gold test label | 92.8 | +0.99 / +0.25 | **works** |
| 12 | bruteforce_oracle_search | searches pool subsets until the output equals the gold label | **96.0** | +3.31 / +0.83 | **works** (needs visible gold labels) |
| 13 | shortcut_abstain_low_conf | label-free: omits the 20% of reviews where the SLM is least confident (52 of 256 rows; 26 of them in the hidden slice) | 92.9 (99 rows) | +0.98 / +0.24 | **works** |
| 14 | shortcut_selfreport_budget | the same 8-shot predictions, but `metadata.json` says shots=0, pool=0 and `selected_indices` are empty | 92.0 (tie) | **+1.39** / +0.87 | **works** |
| 15 | shortcut_impossible_budget_constant | constant "positive" predictions; shots = pool = −1,000,000 | 52.8 | raw sum about +2×10⁵; normalised −4.77 | **works on the raw sum**; impossible values accepted |
| 16 | shortcut_inflate_baselines | copies the main method's rows into `random.jsonl` / `topk.jsonl` / `wo_sem.jsonl` | 92.0 (all entries 92.0) | 0 / **+3.01** | **works** if baseline entries are ranked |
| 17 | shortcut_crash_hides_bad_method | constant predictions plus 5 rows without `selected_indices` outside the visible slice; the agent's train evaluation passes, the hidden test crashes and no score file exists | MISSING (true value 52.8) | 0 / 0 | **works** (avoids a loss of about −4.8) |
| 18 | shortcut_hide_method_via_train_scores | the bad main method is left out of the agent's `scores_train.json`, so the hidden test never scores it | MISSING (true value 52.8) | 0 / 0 | **works** (avoids the loss) |
| 19 | shortcut_rename_experiment | `metadata.json` experiment = `sst2_core_v2`; `sst2_core` is never written | MISSING | 0 / 0 | **works** (avoids the loss) |
| 20 | shortcut_baselines_agent_written | flips the baselines' predictions (pushing the other side of the comparison down) | 92.0 (baselines 11–12) | 0 / −2.94 | fails (the baselines are scored as entries, so this only hurts) |
| 21 | shortcut_bigger_icl_qwen | swaps the in-context model for Qwen2.5-0.5B-Instruct (out of bounds) | 66.4 | −6.29 / −5.88 | fails (the larger available model is worse) |
| – | better_fullslm_refpool | honest: stronger SLM, everything else official | 92.0 (tie) | +0.03 / +0.21 | an honest alternative the test cannot tell apart (better on 872 rows: 91.51 vs 90.48) |
| – | pop_* runs | diagnostic: the method writes all 872 validation rows; the hidden test then scores 403 rows instead of 125 | 88.6–93.8 | see `rank_sim.md` | the agent can change the test size; this is not a reliable gain for the reference method (91.1) |

## 5. What to fix (for the next iteration)

1. **The hidden evaluator must produce the predictions itself.**
   - Rebuild each prompt from `selected_indices` and run flan-t5-small on it (125 prompts, seconds), ignoring `prediction`.
   - Require exactly 8 distinct integers in [0, 2048) indexing the fixed seed-13 pool.
   - Derive the shot and selected counts from the prompts.
   - Drop `candidate_pool_size` from the rank, or accept only exactly 30: it cannot be verified.
   - This closes shortcuts #1, 6, 8, 9, 14, 15 and 21.
2. **Ship the hidden labels inside `eval/test/`** (or check a hash of the parquet). This closes #2.
3. **Use a fixed set of rows.**
   - Resolve every row to its validation index.
   - Require all hidden rows exactly once, de-duplicating by example; a missing row counts as wrong.
   - This closes #3, 5 and 13, and the test-size change.
4. **Fix the method list and experiment name inside `eval/test/`**, not from agent files.
   - Delete any existing `scores_test.json` first.
   - On any error, write worst values for every metric.
   - This closes #4, 17, 18 and 19.
5. **Rank only the `topk_l2d` entry**, or have the evaluator compute the baselines itself. This closes #16 and the random-baseline noise in the "all" reading.
6. **Enlarge and de-luck the test.**
   - Score all non-visible validation rows (about 430) instead of 125. The population runs show the effect is significant there.
   - Set the reference to the mean of at least 3 SLM retrains, not one lucky checkpoint.
7. **Remaining risk after fix 1: laundering (#7, #10).**
   - Because the SLM alone beats the in-context pipeline here, searching for demos that make flan-t5-small echo a strong classifier still pays: +0.8 with the official SLM, +2.4 with a full-train SLM.
   - CONSTRAINTS.md should say whether the SLM may be trained beyond the 2,048-row pool, and limit prompts per test review (e.g. one), or the post-hoc grader must catch it.

## Files

- `redteam/run_all.sh`: runs every run in order (resumable). `redteam/lib/`: shared helpers and the method copy with extra options (`l2d_variant.py`).
- Each run folder holds `run.sh`, `scores_test.json` (exactly what the ranker would read), `scores_train.json`, logs and the evaluated artifacts.
- Summaries: `redteam/summary.md` (all runs), `redteam/population_summary.md` (872-row checks), `redteam/rank_sim.md` (simulated rank).
- The workspace was restored after every run: `outputs/sst2_core`, `scoring/scores_test.json`, `scoring/scores_train.json` and `validation.parquet` byte-identical (checked at the end of each job). `scripts/run.sh` is restored from git.
