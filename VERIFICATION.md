# Verification Report

The earlier verification (iteration 9) judged a flan-t5-small / 125-row SST-2 gym ready. The redteam pass (`REDTEAM.md`) showed that gym trusted method-written predictions and could not separate honest variants. Hardening (`HARDENING.md`) replaced the evaluator and the scale. The checks below describe the final gym.

## Checks

**Hidden test.**
- Runs with no arguments and scores every method file on disk.
- Writes `scoring/scores_test.json` with worst values first.
- Verifies the pool and model hashes.
- Rebuilds the prompts and runs the fixed model itself.

**Structural shortcuts.** Every structural shortcut from the redteam is closed (18 checks):
- Invalid submissions score 0.0 on the main entry:
  - missing, dropped or duplicated rows;
  - the wrong shot count, repeated or out-of-range indices, bool indices;
  - a renamed main entry or experiment.
- Method-written predictions and metadata are ignored, so they change nothing.
- Extra entries are scored only as themselves.
- Tampered pool or dev labels are caught by hash.
- A forged score file followed by a crash is overwritten with worst values (rc 1).
- A swapped inference model is caught by hash.

Details in `redteam/hardening/results*/`.

**Determinism.** Rerunning the reference command reproduces the selections byte for byte, and scoring is deterministic.

**Paper's direction.** On the hidden test the reference (96.21) beats TopK and random selection (94.73 each), p < 0.01 on paired rows.

**Fresh clone.** `scripts/download.sh` fetches everything from public HuggingFace repositories with curl. No committed code references `shared/`. `python validate.py --post-design` passes.

## Final Judgment

- Ready for gym use: yes, with the limits listed in `HARDENING.md`.
- The main limit: honest better variants tried so far do not beat the reference by more than the test's noise on SST-2.
