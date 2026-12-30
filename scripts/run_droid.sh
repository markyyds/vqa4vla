#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
raw_dir="${DROID_RAW:?Set DROID_RAW to your downloaded DROID episode directory}"
python_bin="${DEMO_PYTHON:-python3}"
object_operator="${OBJECT_OPERATOR:-$repo_dir/vqa4vla/operators/integrated_object_mapper/pipeline.py}"
gripper_operator="${GRIPPER_OPERATOR:-$repo_dir/vqa4vla/operators/video_gripper_detection_mapper/pipeline.py}"

for input in "$raw_dir/metadata.parquet" "$raw_dir/state.parquet" "$object_operator" "$gripper_operator"; do
  if [[ ! -f "$input" ]]; then
    echo "Missing required input: $input" >&2
    exit 1
  fi
done

"$python_bin" -m vqa4vla.droid.raw_to_vqa \
  --raw-dir "$raw_dir" \
  --metadata "$raw_dir/metadata.parquet" \
  --state-parquet "$raw_dir/state.parquet" \
  --episode-id "${DROID_EPISODE_ID:-full_001535}" \
  --episode-index "${DROID_EPISODE_INDEX:-1535}" \
  --primary-view "${DROID_PRIMARY_VIEW:-24013089}" \
  --object-operator "$object_operator" \
  --gripper-operator "$gripper_operator" \
  --object-pythonpath "${OBJECT_PYTHONPATH:-$repo_dir/vqa4vla/operators}" \
  --gripper-pythonpath "${GRIPPER_PYTHONPATH:-$repo_dir/vqa4vla/operators}" \
  --vlm-model "${VLM_MODEL:?Set VLM_MODEL to the model served by your VLM endpoint}" \
  --vlm-url "${VLM_URL:-http://127.0.0.1:8000/v1}" \
  --gpu "${DEMO_GPU:-0}" \
  --output "$repo_dir/output/raw_episode"

"$python_bin" -m vqa4vla.droid.compile_droid_29 \
  --run-dir "$repo_dir/output/raw_episode"

"$python_bin" -m vqa4vla.training.export_rl_dataset \
  --input "$repo_dir/output/raw_episode/droid_29_vqa.json" \
  --output "$repo_dir/output/raw_episode/rl_training"
