#!/usr/bin/env bash
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
PYTHON=${PYTHON:-python3}
RAW=${ROBOCASA_RAW:-"$REPO/examples/robocasa_raw"}
OUTPUT=${ROBOCASA_OUTPUT:-"$REPO/output/robocasa_episode"}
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
"$PYTHON" -m vqa4vla.robocasa.download_robocasa_episode --output "$RAW"
"$PYTHON" -u -m vqa4vla.robocasa.robocasa_raw_to_ir --raw "$RAW" --output "$OUTPUT"
"$PYTHON" -m vqa4vla.robocasa.compile_robocasa_39 --output "$OUTPUT"
"$PYTHON" -m vqa4vla.robocasa.verify_robocasa_demo --output "$OUTPUT"

"$PYTHON" -m vqa4vla.training.export_rl_dataset \
  --input "$OUTPUT/robocasa_39_vqa.json" --output "$OUTPUT/rl_training"
