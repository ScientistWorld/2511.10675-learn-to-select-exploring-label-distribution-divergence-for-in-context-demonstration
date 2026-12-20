# Train/Test Evaluation Design Notes (final, after hardening)

## Separation

**Shared code.** `eval/train/evaluate.py` and `eval/test/evaluate.py` share no code. Each is self-contained, and neither imports `method/`.

**Train slice.** It scores the SST-2 dev split (872 rows). Its labels sit in `data/downloads/sst2/dev.jsonl` and are checked by SHA-256.

**Hidden test.** It scores the SST-2 test split (1,821 rows).
- Answers: only in `eval/test/data/sst2_test.jsonl`.
- Inputs: `data/downloads/sst2/test_inputs.jsonl` carries the texts without labels.

## Fixed by the evaluator

- **Experiment and main entry.** The experiment (`sst2_core`) and the required main entry (`topk_l2d.jsonl`) are fixed. Every other `*.jsonl` in `outputs/sst2_core/` is scored too.
- **Prompt.** Template, instruction line and label words (` negative` / ` positive`, each a single token).
- **Inference model.** Qwen2.5-1.5B-Instruct at revision `989aa79`.
  - Its weights, config and tokenizer files are checked by SHA-256.
  - Settings: float32, eager attention, TF32 off, batch size 1.
- **Budget.** 8 distinct integer pool indices per row.
- **Pool and test size.** The demonstration pool (canonical SHA-256) and the test size are fixed.
- **Baselines.** Random and TopK selections are fixed files in `eval/*/baselines/`, built by `eval/*/build_baselines.py`.

## Failing closed

- The score file is written with worst values first, atomically. A directory or symlink at the score path is removed first.
- Any of the following scores worst (0.0) on every metric of the affected entry:
  - an invalid submission;
  - a missing main entry;
  - a pool, label or model hash mismatch.
- An unexpected exception writes worst values for the whole run and exits with rc 1.

## Not scored on the hidden test

Baselines are reported only by the development evaluator, with `--baselines`. This keeps the hidden test light: 1,821 prompts.
