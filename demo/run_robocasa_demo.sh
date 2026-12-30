#!/usr/bin/env bash
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
PYTHON=${PYTHON:-python3}
RAW=${ROBOCASA_RAW:-"$REPO/demo/example/robocasa_raw"}
OUTPUT=${ROBOCASA_OUTPUT:-"$REPO/demo/output/robocasa_episode"}
# Set PYTHON to an existing environment to avoid installing dependencies.
if ! "$PYTHON" -c 'import mujoco, numpy, cv2, PIL; import importlib.util; assert importlib.util.find_spec("robosuite")' >/dev/null 2>&1; then
  ENV_DIR=${ROBOCASA_ENV:-"$REPO/.venv-robocasa"}
  "$PYTHON" -m venv "$ENV_DIR"
  PYTHON="$ENV_DIR/bin/python"
  mkdir -p "$ENV_DIR/tmp" "$ENV_DIR/pip-cache"
  export TMPDIR="$ENV_DIR/tmp"
  export PIP_CACHE_DIR="$ENV_DIR/pip-cache"
  "$PYTHON" -m pip install 'numpy==1.26.4' 'mujoco==3.3.1' 'opencv-python-headless==4.11.0.86' Pillow
  # Only robosuite's packaged robot meshes are needed for native state replay.
  "$PYTHON" -m pip install --no-deps 'robosuite==1.5.2'
fi
if [[ "$(uname)" == Linux ]]; then
  export MUJOCO_GL=${MUJOCO_GL:-egl}
fi
"$PYTHON" "$REPO/demo/download_robocasa_episode.py" --output "$RAW"
"$PYTHON" -u "$REPO/demo/robocasa_raw_to_ir.py" --raw "$RAW" --output "$OUTPUT"
"$PYTHON" "$REPO/demo/compile_robocasa_39.py" --output "$OUTPUT"
"$PYTHON" "$REPO/demo/verify_robocasa_demo.py" --output "$OUTPUT"

"$PYTHON" "$REPO/demo/export_rl_dataset.py" \
  --input "$OUTPUT/robocasa_39_vqa.json" --output "$OUTPUT/rl_training"
