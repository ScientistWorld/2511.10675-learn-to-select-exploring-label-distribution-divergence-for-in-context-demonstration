#!/bin/bash
# WEAKER variant (less training): SLM fine-tuned for only 0.1 epoch (~13 steps), so its
# label distributions are close to uninformative. Everything else as the reference.
source /home/user/redteam/lib/common.sh
rt_begin "$(dirname "$0")"
rt_run method python redteam/lib/l2d_variant.py --train-seed 13 --slm-epochs 0.1 \
  --ckpt-dir "$RT_CKPT/$RT_NAME" --dump-probs "$RT_DIR/artifacts/slm_test_probs.json"
rt_agent_train_eval
rt_hidden_test
