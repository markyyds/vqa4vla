# What to Teach Before Acting: Revisiting Embodied VQA for VLA Models

**ICLR 2027** · Mark Zhao\*, Qirui Jiao\*, Ying Shen, Daoyuan Chen, Yaliang Li<br>
\* Equal contribution

[Project website and interactive demo](https://markyyds.github.io/what-to-teach-before-acting/) · [Paper PDF](https://markyyds.github.io/what-to-teach-before-acting/assets/what-to-teach-before-acting-086d95ad.pdf) · [Dataset attribution](demo/ATTRIBUTION.md)

This repository turns robot episodes into visual questions, answers, and reward targets.
It includes episode demos, annotation operators, and data export for GRPO.
The full training corpus, model weights, and policy training runs are outside this release.

## Getting started

Run the commands below from the repository root. Start with RoboCasa for a
self-contained example that downloads its inputs. For DROID, prepare a raw
episode and the [operator environment](demo/operators/README.md) first.

```bash
git clone https://github.com/markyyds/vqa4vla.git
cd vqa4vla
```

## RoboCasa

```bash
bash demo/run_robocasa_demo.sh
```

Downloads one raw episode, replays its simulation states at 720p, extracts scene
IR, and constructs 40 VQA records covering 39 family interfaces. Questions,
answers, image overlays, and IR evidence are in the generated `index.html`.
See [the RoboCasa guide](demo/ROBOCASA.md) for setup and annotation definitions.

## DROID

```bash
DROID_RAW=/path/to/droid/episode \
DEMO_PYTHON=/path/to/annotation-env/bin/python \
VLM_MODEL=your-served-model bash demo/run_droid_demo.sh
```

Supply a downloaded DROID episode through `DROID_RAW`. The directory must contain
three camera MP4s, `metadata.parquet`, and `state.parquet`.

Runs the included object and gripper operators on one episode, then constructs
29 family examples. Requires SAM3 weights and a running VLM endpoint.
See [the demo guide](demo/README.md) for configuration and label definitions.

## RL training data

We use [Trinity-RFT](https://github.com/agentscope-ai/Trinity-RFT) as the framework
for Group Relative Policy Optimization (GRPO) training.

Run both raw-episode pipelines and export one source-tagged RL dataset:

```bash
DROID_RAW=/path/to/droid/episode \
DEMO_PYTHON=/path/to/annotation-env/bin/python \
VLM_MODEL=your-served-model bash demo/run_all_demos.sh
```

The output `demo/output/rl_training/rl_vqa.json` contains RoboCasa and DROID
records, with packaged images and typed reward targets.
See [the training guide](demo/TRAINING.md) for the record contract, rewards,
and annotation methods.

## IR provenance

Every generated VQA is rendered from a saved typed task IR. The exporter requires
its hash and item ID and rejects records whose prompt, images, answer, or reward
target differs from the IR. Generated datasets include their task IR and model
annotation traces. Verify the output with:

```bash
python3 demo/verify_rl_dataset.py --dataset demo/output/rl_training/rl_vqa.json
```

## Unit tests

Use Python 3.11 in a virtual environment. These checks run without downloading
robot episodes or starting a model server.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt
PYTHONPATH=demo python -m unittest discover -s demo/training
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
