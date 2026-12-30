# RL dataset

## Generate and verify

Prepare a DROID episode, an annotation environment with SAM3, and a served VLM:

```bash
DROID_RAW=/path/to/droid/episode \
DEMO_PYTHON=/path/to/annotation-env/bin/python \
VLM_MODEL=your-served-model bash demo/run_all_demos.sh
```

The runner writes `demo/output/rl_training/rl_vqa.json`, containing 29 DROID
records and 40 RoboCasa records across 39 families. Images, task IR, model
annotation inputs and responses, and a hash manifest are packaged alongside it.

```bash
python3 demo/verify_rl_dataset.py --dataset demo/output/rl_training/rl_vqa.json
```

To merge existing outputs:

```bash
python3 demo/export_rl_dataset.py \
  --input demo/output/robocasa_episode/robocasa_39_vqa.json \
  --input demo/output/raw_episode/droid_29_vqa.json \
  --output demo/output/rl_training
```

## Record format

The dataset is a JSON array.

| Field | Meaning |
| --- | --- |
| `id` | Unique ID prefixed by dataset source |
| `data_source` | `robocasa` or `droid` |
| `images` | Image paths relative to the dataset directory |
| `messages` | User prompt with one `<image>` marker per image |
| `answer` | Reference value |
| `reward_spec` | Target type, output schema, tolerance, and point count |
| `reward_model` | Rule reward with a serialized copy of `reward_spec` |
| `metadata` | Episode, family, annotation method, and IR provenance |

Prompts request the final value inside `<answer>...</answer>`. Point coordinates
are normalized to `[0,1000]`. Family names containing `|bbox` use the same
single-point output schema as the other localization families.

The exporter validates each record against its saved task IR, checks reference
answers and image counts, and packages image and annotation hashes. The dataset
verifier checks the packaged records independently.

## Training integration

GRPO training uses [Trinity-RFT](https://github.com/agentscope-ai/Trinity-RFT).
The export provides prompts, images, and rule-based reward targets for a trainer
adapter. `load_dataset` resolves image paths:

```python
import sys
sys.path.insert(0, "demo")

from export_rl_dataset import load_dataset
from training.rewards import score_response

rows = load_dataset("demo/output/rl_training/rl_vqa.json")
row = rows[0]
# Pass messages and images to the model.
reward = score_response(model_response, row["reward_spec"])
```

`compute_score(data_source, solution_str, ground_truth, extra_info=None)` exposes
the reward adapter. `ground_truth` is the serialized `reward_model.ground_truth`.
Image preprocessing and batch loading are handled by the trainer.

## Rewards

Correct responses receive 1.0. Choice labels are matched exactly. Point distance,
presence-point matching, and trajectory RMSE use a tolerance of 40 normalized
coordinate units. Trajectories must have the required point count.

Geometric partial credit is `0.35 * exp(-error/tolerance)`; numeric-range partial
credit uses a weight of 0.15. Trajectories shorter than 25% of the reference path
receive a linear collapse penalty up to 0.20. Invalid output format receives
`-0.1` by default, configurable through `extra_info.invalid_format_penalty`.

## Annotation and temporal targets

RoboCasa labels are computed from simulator state, calibrated cameras, visible
instances, and physical contacts. Planning uses the task roles and current
contact, grasp, and placement state. See [ROBOCASA.md](ROBOCASA.md).

DROID object and gripper tracks use every frame of the input episode. Contact
and spatial labels are computed from tracked geometry. Destination labels use
VLM view selection followed by single-image grounding. Semantic labels are
produced by the VLM from the supplied visual context. The gripper signal supplies
a separate coarse anchor on the state timeline. See [README.md](README.md).

RoboCasa trajectories use one current image and eight future waypoints over ten
simulator frames at 20 Hz, excluding the current point. DROID trajectories use
ordered gripper-box centers across the observed episode, interpolated to eight
or ten points. Records include the source frame indices and temporal horizon.

`vqa_templates.py` defines output clauses and validates prompt/target schemas.
Each compiler saves typed task IR before rendering answers. The export packages
per-record IR in `task_ir/droid/` and `task_ir/robocasa/`.
