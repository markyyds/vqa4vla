# What to Teach Before Acting: Revisiting Embodied VQA for VLA Models

**ICLR 2027** · Mark Zhao\*, Qirui Jiao\*, Ying Shen, Daoyuan Chen, Yaliang Li<br>
\* Equal contribution

[Project website and interactive demo](https://markyyds.github.io/what-to-teach-before-acting/) · [Paper PDF](https://markyyds.github.io/what-to-teach-before-acting/assets/what-to-teach-before-acting-086d95ad.pdf) · [Dataset attribution](docs/ATTRIBUTION.md)

This repository turns robot episodes into visual questions, answers, and reward targets.
It includes episode demos, annotation operators, and data export for GRPO.
The full training corpus, model weights, and policy training runs are outside this release.

## Repository layout

| Directory | Contents |
| --- | --- |
| [vqa4vla/](vqa4vla/) | DROID and RoboCasa pipelines, annotation operators, shared task representations, and rewards |
| [scripts/](scripts/) | Episode runners and dataset export and verification commands |
| [examples/](examples/) | HTML template for the episode gallery |
| [docs/](docs/) | Setup, annotation methods, training data format, and attribution |
| [tests/](tests/) | Unit tests for generation, templates, task representations, and rewards |

## Getting started

Run the commands below from the repository root. Start with RoboCasa for a
self-contained example that downloads its inputs. For DROID, prepare a raw
episode and the [operator environment](vqa4vla/operators/README.md) first.

```bash
git clone https://github.com/markyyds/vqa4vla.git
cd vqa4vla
```

## RoboCasa

```bash
bash scripts/run_robocasa.sh
```

Downloads one raw episode, replays its simulation states at 720p, extracts scene
IR, and constructs 40 VQA records covering 39 family interfaces. Questions,
answers, image overlays, and IR evidence are in the generated `index.html`.
See [the RoboCasa guide](docs/ROBOCASA.md) for setup and annotation definitions.

## DROID

```bash
DROID_RAW=/path/to/droid/episode \
DEMO_PYTHON=/path/to/annotation-env/bin/python \
VLM_MODEL=your-served-model bash scripts/run_droid.sh
```

Supply a downloaded DROID episode through `DROID_RAW`. The directory must contain
three camera MP4s, `metadata.parquet`, and `state.parquet`.

Runs the included object and gripper operators on one episode, then constructs
29 family examples. Requires SAM3 weights and a running VLM endpoint.
See [the DROID guide](docs/DROID.md) for configuration and label definitions.

## RL training data

We use [Trinity-RFT](https://github.com/agentscope-ai/Trinity-RFT) as the framework
for Group Relative Policy Optimization (GRPO) training.

Run both raw-episode pipelines and export one source-tagged RL dataset:

```bash
DROID_RAW=/path/to/droid/episode \
DEMO_PYTHON=/path/to/annotation-env/bin/python \
VLM_MODEL=your-served-model bash scripts/run_all.sh
```

The output `output/rl_training/rl_vqa.json` contains RoboCasa and DROID
records, with packaged images and typed reward targets.
See [the training guide](docs/TRAINING.md) for the record contract, rewards,
and annotation methods.

## IR provenance

Every generated VQA is rendered from a saved typed task IR. The exporter requires
its hash and item ID and rejects records whose prompt, images, answer, or reward
target differs from the IR. Generated datasets include their task IR and model
annotation traces. Verify the output with:

```bash
python3 scripts/verify_rl_dataset.py --dataset output/rl_training/rl_vqa.json
```

## Unit tests

Use Python 3.11 in a virtual environment. These checks run without downloading
robot episodes or starting a model server.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests
```

## Citation

```bibtex
@inproceedings{zhao2027what,
  title = {What to Teach Before Acting: Revisiting Embodied {VQA} for {VLA} Models},
  author = {Zhao, Mark and Jiao, Qirui and Shen, Ying and Chen, Daoyuan and Li, Yaliang},
  booktitle = {International Conference on Learning Representations},
  year = {2027}
}
```
