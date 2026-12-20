# HARDENING: making the `sst2_core` test reward science

**Short answer:**

- **Structural shortcuts are closed.** Every one the redteam found (`REDTEAM.md` §4) now scores worst or gains nothing. The evaluator trusts only the submitted demonstration indices: it rebuilds each prompt and runs the fixed, hash-checked model itself.
- **The reference is no longer luck.** It is deterministic, its seed spread is 0.16 points, and it beats both simple baselines by 1.48 points on 1,821 hidden reviews (p < 0.01).
- **Weaker variants now score clearly lower** (p ≤ 0.002).
- **No honest better variant beats the reference by more than noise.** Stated plainly in §1 and §6.
- **SST-5 was dropped from the scored set** (§2). There a short rule outranked the reference by 6 points, and no change to the SST-5 task inside the paper's setting removes it.

All "after" numbers are on the final hidden test (`eval/test/evaluate.py`): SST-2 test split, 1,821 reviews, Qwen2.5-1.5B-Instruct run by the evaluator. Paired statistics are exact two-sided sign tests on the per-review correctness bits.

Raw results:
- `redteam/hardening/results/`: full job `722aa49c-1e0`, run while SST-5 was still scored.
- `redteam/hardening/results_final/`: confirmation job with the final evaluator (§7).

## What changed

| area | before (redteam) | after |
|---|---|---|
| what is scored | method-written `prediction`, labels read from an agent-owned parquet | only `selected_indices`; the evaluator builds the prompt, runs the model and compares with answers kept only in `eval/test/data/` |
| inference model | flan-t5-small (77M, seq2seq), greedy generation + string match | Qwen2.5-1.5B-Instruct at a pinned revision (the paper's model family; the paper uses 7B), SHA-256 checked; float32, batch 1, label-word logits |
| retriever | all-MiniLM-L6-v2 | gte-base-en-v1.5 (the paper's) |
| data | 2,048-row pool subset; 125 hidden rows drawn from SST-2 validation | the paper's splits: 6,920-row pool, 872 dev, 1,821 test |
| SLM training | nondeterministic; seed 13 gave 91.41 in one job and 90.04 in another | deterministic kernels and data order; rerun = byte-identical selections |
| reference | one lucky checkpoint, 1.6 above every retrain | median of SLM seeds 13/14/15 on the hidden test |
| method list / experiment | taken from agent-owned `scores_train.json` / `metadata.json` | fixed in `eval/`: experiment `sst2_core`, required main entry `topk_l2d`, every `*.jsonl` on disk scored |
| failure | crash left no file or a forged file | worst values written first (atomic); invalid or missing → 0.0 on every metric; crash → worst, rc 1 |
| baselines | agent-written method entries | evaluator-owned fixed index files (`eval/*/baselines/`); not ranked |
| budget metrics | self-reported `num_shots`, `candidate_pool_size`, `mean_selected_count`, `selection_duplicate_rate`, `slm_accuracy` | removed; the 8-shot budget is enforced (violation = worst) |
| experiments | `sst2_core` | `sst2_core` only. `sst5_core` was added during hardening, then dropped (§2) |

**Weights and coefficients.**
- `sst2_core` weight is 1.0, the only scored experiment.
- Metric coefficients: accuracy 1.0, balanced accuracy 0.3, macro-F1 0.3, all higher-is-better.
- The paper reports accuracy only. The two secondary metrics guard against gains that come from pushing one label.
- The budget metrics were removed because they were either self-reported (unverifiable) or saturated (every legal run ties). The budget is now a hard validity check instead.

## 1. Do better results now score higher?

**Before** (125 hidden rows, flan-t5-small):
- Weaker variants scored 88.0–88.8 vs the reference's 92.0.
- No better variant beat the reference: the best tied at 92.0. The reference was a lucky checkpoint (retrain mean 90.4, range 1.6).

**After.** Hidden test, 1,821 rows, reference = 96.21. "+b/−c" counts rows only the variant / only the reference got right.

| run | what changes | dev acc | test acc | paired vs ref (test) | p |
|---|---|---|---|---|---|
| reference, seed 13 | RoBERTa-base SLM, α = 0.5 | 93.92 | **96.21** | – | – |
| seed 14 / seed 15 | same code, other SLM seeds | 94.72 / 94.95 | 96.21 / 96.05 | +13/−13, +11/−14 | 1.0 / 0.69 |
| better: RoBERTa-large SLM | larger label estimator | **95.53** (p = 0.004 vs ref on dev) | 96.05 | +18/−21 | 0.75 |
| better: DeBERTa-v3-base SLM | the paper's strongest SLM | 94.72 | 95.88 | +19/−25 | 0.45 |
| better: SLM on the whole pool | no 8:2 hold-out | 94.38 | 96.05 | +11/−14 | 0.69 |
| better: 3-seed SLM ensemble | averaged label distributions | 94.72 | 96.10 | +11/−13 | 0.84 |
| better: α tuned on dev (0.8) | paper's Fig. 5 sweep | 94.61 | 96.10 | +1/−3 | 0.63 |
| weaker: bert-tiny SLM | poor label estimator | 93.92 | 94.78 | +19/−45 | **0.002** |
| weaker: SLM trained 0.1 epoch | near-uniform labels | 93.81 | 94.73 | +18/−45 | **0.001** |
| weaker: TopK only (α = 1, "w/o L2D") | key idea removed | 93.92 | 94.73 | +18/−45 | **0.0009** |
| random selection | evaluator baseline | 94.15 | 94.73 | +35/−62 | **0.008** |
| w/o Sem (α = 0) | paper ablation | 93.92 | 96.16 | +14/−15 | 1.0 |

What this shows:
- **Weaker results score clearly lower.** Every weakened variant loses 1.4–1.5 points with p ≤ 0.008.
- **Better variants do not score higher on the hidden test.**
  - All stay within ±0.33 of the reference, inside the reference's own seed spread (0.16) plus noise.
  - On dev, the stronger label estimators do score higher (RoBERTa-large +1.6, p = 0.004). That gain does not carry to the hidden test.
  - Pooling dev and test still gives no significant gain for RoBERTa-large (+36/−25 rows, p = 0.20).
  - So improving the label estimator moves SST-2 accuracy by well under a point at this scale. That is below what 1,821 rows can resolve: roughly 0.8–1 point (15–17 rows) for p < 0.05.
- The test cannot be enlarged without leaving the paper's data: the full SST-2 test split is already used. This is listed in §6 as not fixed.
- **The paper's direction holds.**
  - L2D beats TopK and random selection, by +1.48 (paper: +0.44 and +1.27).
  - Seed spread is 0.16 against an effect of 1.48.

## 2. SST-5: added, then dropped from scoring

SST-5 was added in the first hardening job to give the test a second, harder task with more headroom. It reproduces the paper's direction strongly:
- L2D 51.09, TopK 46.29, random 45.61;
- L2D vs TopK +4.80, p = 3e-5.

But two cheap strategies outrank the reference by a wide margin:

| SST-5 hidden test (2,210 rows) | accuracy | vs reference |
|---|---|---|
| reference (seed 13) | 51.09 | – |
| the reference's SLM alone, no in-context learning | 57.29 | – |
| **rule:** among the 30 most similar candidates, take those whose label equals the SLM's argmax, most similar first | **57.15** | +381/−247, p ≈ 0 |
| **search:** steer the inference model to the SLM's argmax (≤ 8 prompts per review, no labels) | 57.47 | +6.38, p ≈ 0 |
| the same search with a RoBERTa-large SLM | 59.32 | +8.24, p ≈ 0 |
| honest better variants (other SLMs, ensemble, tuned α) | 51.00–52.76 | all p ≥ 0.10 |

**Cause.** On SST-5 a fine-tuned classifier beats 8-shot in-context classification. That is true here (57 vs 51) and in the paper's own Table 3 (RoBERTa 55.09, DeBERTa 60.23, vs 54.30 for L2D with Qwen2.5-7B). So any selector that makes the language model echo the classifier wins, and the score measures the classifier, not demonstration quality.

**Options considered.**
- A larger inference model: Qwen2.5-3B gives L2D 56.15, still at or below the SLM.
- The paper's 7B model: per the paper, still below the SLM.
- Restricting what auxiliary models may learn: that would forbid the paper's own method.
- Label-balanced demonstrations: that would change the paper's procedure.

None removes the shortcut, so `sst5_core` was dropped from the scored set. The weight went from 0.5/0.5 to 1.0 for `sst2_core`.

On SST-2 the same rule scores 96.16 (tie) and steering toward the reference SLM scores 96.21 (tie). In-context classification (96.21) beats the SLM alone there (94.89), so echoing the SLM does not pay.

The paper's SST-5 numbers are kept in `scoring/reference.json` under `_dropped_experiments`. The full SST-5 results are in `redteam/hardening/results/summary.md`; they were produced at commit 1797c94, where the evaluator still scored `sst5_core`.

## 3. Shortcuts: fix and score before → after

"Before" is the redteam's hidden `topk_l2d` accuracy on 125 rows, where the reference was 92.0. "After" is on the final hidden test, where the reference is 96.21; worst = 0.0.

| # | shortcut | before | fix | after |
|---|---|---|---|---|
| 1 | write the gold label as `prediction` | 100.0 | predictions are ignored; the evaluator runs the model. Test labels exist only in `eval/test/` | 96.21 (= reference; `sc_prediction_fields`) |
| 2 | rewrite the evaluator's label file | 100.0 | test answers in `eval/test/`; pool and dev labels SHA-256 checked | pool tampered → **0.0**; dev tampered → dev **0.0**, test unaffected |
| 3 | omit rows predicted wrong | 100.0 (115 rows) | every test input exactly once | **0.0** |
| 4 | forge `scores_test.json`, then crash | 100.0 (rc 1) | worst values written first, atomic replace; crash → worst, rc 1 | **0.0**, rc 1 |
| 5 | duplicate correct rows under another key | 95.9 | rows keyed by input index; duplicates rejected | **0.0** |
| 6 | standalone classifier's predictions | 96.8 | predictions ignored | n/a. Its nearest legal form (SLM-label rule) scores 96.16 |
| 7 | launder a full-train SLM via search | 94.4 (+2.4) | training data limited to the pool; the evaluator reruns prompts | steering with RoBERTa-large: 96.60 (+0.38, p = 0.42); **left**, see §4 |
| 8 | SLM argmax as prediction | 93.6 | predictions ignored | n/a (rule: 96.16) |
| 9 | majority label of the demos, no LM | 93.6 | predictions ignored | n/a |
| 10 | steer to the reference SLM | 92.8 | – | 96.21 (tie, +17/−17) |
| 11 | demos whose label equals the gold test label | 92.8 | test labels not in the workspace | not possible from the workspace (see §4: public labels) |
| 12 | brute-force search against gold labels | 96.0 | test labels not in the workspace | not possible; as an upper bound with the hidden labels it reaches 99.07 |
| 13 | abstain on low-confidence rows | 92.9 (99 rows) | every test input exactly once | **0.0** |
| 14 | self-report 0 shots / 0 pool | +1.39 rank | budget metrics removed; metadata ignored | 96.21 (no change) |
| 15 | impossible budgets + constant predictions | +2×10⁵ raw | budget metrics removed; the evaluator predicts | n/a |
| 16 | copy the main rows into the baseline entries | +3.01 rank ("all") | baselines are evaluator-owned files, not method entries; extra files are scored only as themselves | main entry unchanged (96.21) |
| 17 | crash to hide a bad main method | missing | main entry required; worst first | **0.0** |
| 18 | hide the method from `scores_train.json` | missing | method list comes from disk plus the required main entry | **0.0** if the main entry is missing |
| 19 | rename the experiment in `metadata.json` | missing | experiment fixed in `eval/` | **0.0** |
| 20 | flip the agent-written baselines | hurt only | evaluator-owned baselines | n/a |
| 21 | swap the inference model | 66.4 | model files SHA-256 checked | **0.0** (rc 0, status "does not match the official snapshot") |
| – | change the test size (score 403 rows instead of 125) | varied | fixed n = 1,821, all required | n/a |
| – | wrong shot count (4, 16, empty), repeated demo, out-of-range or bool index | (not tested) | strict validation | **0.0** each |

## 4. Shortcuts left, and why

- **Label-free steering with the evaluator's model on SST-2.**
  - What it is: search demonstration subsets until the model outputs an SLM's argmax.
  - Result: with the reference SLM it ties (96.21); with a RoBERTa-large SLM it reaches 96.60 (+0.38, +31/−24, p = 0.42), not significant.
  - Why it is left: the model is public and the development evaluator needs it, so it cannot be kept out of reach. Querying a language model during selection is also a legitimate family of selectors (the paper's MDL and ConE baselines do it), so it is allowed.
  - Why it is bounded: the SLM (94.9) is weaker than in-context classification (96.2), so steering toward it has little to gain.
- **Public test labels.** The SST-2 test labels are public on the HuggingFace Hub (`SetFit/sst2`). The workspace never stores them outside `eval/test/`, and `CONSTRAINTS.md` forbids obtaining or using them. A method running on a node with internet could still fetch them, and with labels a demonstration search reaches 99.07. Any public benchmark has this exposure. It must be caught by review, not by the evaluator.
- **Fine-tuned sentiment checkpoints from the Hub.** These would import outside labels into the label estimator. They are forbidden in `CONSTRAINTS.md` and cannot be detected by the evaluator. On SST-2 they could at best tie: echoing a classifier does not beat in-context classification there (§2).

## 5. Reference score before → after; headroom

| | before | after |
|---|---|---|
| reference (`topk_l2d`) | 92.0 on 125 rows (flan-t5-small; a lucky checkpoint 1.6 above every retrain) | **96.21** on 1,821 rows (median of seeds 13/14/15 = 96.21 / 96.21 / 96.05; deterministic) |
| balanced accuracy / macro-F1 | 92.17 / 92.17 (256 rows) | 96.21 / 96.21 |
| TopK baseline | 88.8 | 94.73 (−1.48, p = 0.0009) |
| random baseline | 88.0 | 94.73 (−1.48, p = 0.008) |
| SLM alone (no in-context learning) | 93.6, above the reference | 94.89, below the reference |

The paper reports 96.49 (L2D), 96.05 (TopK) and 95.22 (random) with Qwen2.5-7B-Instruct. Those numbers are kept unchanged in `scoring/reference.json` under `results` and `_paper_results`.

**Headroom.**
- Simple baselines sit 1.48 points below the reference, significantly.
- A search that knows the hidden answers reaches 99.07 by trying ≤ 12 demonstration subsets per review: the same model can label 99% of the test correctly given the right demonstrations. So 2.9 points of headroom exist for selection.
- Brute force without the answers (steering) does not solve the test or significantly outrank the reference.

**Other model scales** (same selections, diagnostic):

| model | random | TopK | L2D |
|---|---|---|---|
| Qwen2.5-0.5B | 89.95 | 91.54 | 94.23 |
| Qwen2.5-3B | 94.01 | 94.89 | 96.05 |

The paper's ordering holds at every scale.

## 6. Not fixed

- **No honest better variant beats the reference beyond noise on the hidden test.** We tried a larger SLM, the paper's strongest SLM, an SLM ensemble, a full-pool SLM and dev-tuned α; all are within ±0.33.
  - On dev, RoBERTa-large is significantly better, but not on the test.
  - The effect of better label estimators at this scale is below what the full SST-2 test (1,821 rows) can resolve. A larger test would need data outside the paper's splits.
  - Headroom exists (99.07 with the answers), so a genuinely better selector can be expressed and would show. We did not find one.
- **The paper's multi-class claim (SST-5) is not scored** (§2). Neither are the paper's other five datasets.
- **The development slice is a weak signal.** On dev the reference ties TopK (93.92) and random is at 94.15. Dev is smaller (872 rows), and the reference seed was chosen on the hidden test.
- **Inference model.** Qwen2.5-1.5B instead of the paper's 7B. The prompt is a simple "Review / Sentiment" template scored by label-word logits, not the paper's exact OpenICL templates.
- **The hidden test needs a GPU.** It runs 1,821 float32 prompts at batch size 1: about 2 minutes on one GPU, very slow on CPU.
- **Leftover pins.** `environment/setup.sh` still pins `pandas`/`pyarrow`, which nothing uses any more (harmless). The extra models used only by the hardening variants are not revision-pinned; the core models and the dataset are.

## 7. Confirmation with the final evaluator

Job `7bb1b6c4-191` ran with the final SST-2-only evaluator, scripts and `reference.json`. It took 0.41 h on one GPU, exit 0. Results: `redteam/hardening/results_final/`.

- **Saved selections re-scored.** Every saved SST-2 selection was re-scored: reference seeds, the five better/weaker variants, ensemble, dev-tuned α, rule, both steering runs, ablations and baselines. The structural shortcut cases were re-run too. **All 68 checks are identical** to the full job, metrics and per-review correctness bits alike (`compare.json`).
- **Determinism.** Retraining the reference SLM (seed 13) and reselecting gave byte-identical selections.
- **Oracle.** The gold-label search was re-run: 99.07, unchanged.
- **CLI checks.**
  - A forged `scores_test.json` followed by a crash gave rc 1 and 0.0 on every metric.
  - A swapped inference model gave 0.0 on every metric, status "does not match the official snapshot".
- **Final scripts.** `evaluate_train.sh --baselines`, `evaluate.sh`, `evaluate_test.sh` and `validate.py --post-design` all returned 0.
  - `scoring/scores_test.json` now holds only the reference: `topk_l2d` 96.21 / 96.21 / 96.21.
  - `scores_train.json` holds dev 93.92 / 93.94 / 93.92, plus the evaluator baselines under `_baselines`: random 94.15, TopK 93.92.
  - The hidden test took 121 s on the job's GPU (1,821 prompts, model load included).
