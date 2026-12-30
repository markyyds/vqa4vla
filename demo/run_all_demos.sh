#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd "$(dirname "$0")/.." && pwd)"
: "${VLM_MODEL:?Set VLM_MODEL to the model served by your VLM endpoint}"
bash "$repo_dir/demo/run_robocasa_demo.sh"
bash "$repo_dir/demo/run_droid_demo.sh"
"${DEMO_PYTHON:-python3}" "$repo_dir/demo/export_rl_dataset.py" \
  --input "${ROBOCASA_OUTPUT:-$repo_dir/demo/output/robocasa_episode}/robocasa_39_vqa.json" \
  --input "$repo_dir/demo/output/raw_episode/droid_29_vqa.json" \
  --output "$repo_dir/demo/output/rl_training"

"${DEMO_PYTHON:-python3}" "$repo_dir/demo/verify_rl_dataset.py" \
  --dataset "$repo_dir/demo/output/rl_training/rl_vqa.json"
