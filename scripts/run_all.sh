#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
: "${VLM_MODEL:?Set VLM_MODEL to the model served by your VLM endpoint}"
bash "$repo_dir/scripts/run_robocasa.sh"
bash "$repo_dir/scripts/run_droid.sh"
"${DEMO_PYTHON:-python3}" -m vqa4vla.training.export_rl_dataset \
  --input "${ROBOCASA_OUTPUT:-$repo_dir/output/robocasa_episode}/robocasa_39_vqa.json" \
  --input "$repo_dir/output/raw_episode/droid_29_vqa.json" \
  --output "$repo_dir/output/rl_training"

"${DEMO_PYTHON:-python3}" -m vqa4vla.training.verify_rl_dataset \
  --dataset "$repo_dir/output/rl_training/rl_vqa.json"
