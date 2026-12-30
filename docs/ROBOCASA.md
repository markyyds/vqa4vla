# RoboCasa demo

```bash
bash scripts/run_robocasa.sh
```

The runner downloads one episode, renders its saved states at 720p, extracts
scene IR, builds VQA records, and verifies the results. Set `PYTHON` to reuse an
existing environment. `ROBOCASA_RAW`, `ROBOCASA_OUTPUT`, and `ROBOCASA_ENV`
override the input, output, and environment directories. Linux rendering uses
EGL; `MUJOCO_EGL_DEVICE_ID` selects the GPU.

## Input

The demo downloads episode `PickPlaceCounterToStove/20250819/episode_000009` from
[NVIDIA's kitchen demonstration dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos)
(CC BY 4.0): “Pick the fish from the plate and place it in the pan.”

Its scene model, metadata, parquet, and 189 simulation states are pinned to
revision `522e4ffa3bb9d9729f79b241c65fc9e589f2659c`. Rendering uses the recorded
states and camera configurations at 1280×720. The downloader fetches only the
XML-referenced assets, checks ZIP CRCs, and records revisions and SHA-256 hashes
in `download_manifest.json`.

Robot meshes come from robosuite. Scene assets come from the official RoboCasa
HF archive and mirrors of the Lightwheel archives. Downloaded assets are ignored
by Git; their sources and revisions are recorded in the manifest.

## Annotation

| Operator | Output |
| --- | --- |
| State replay | Recorded time, qpos, qvel, and activation restored with `mj_forward` |
| Cameras | Calibrated projections and synchronized left/right views |
| Instance segmentation | Visible boxes and interior points |
| Depth | Metric depth maps |
| Contact | Finger-object and object-receptacle contacts with 3D positions |
| Grasp | Simultaneous contact with opposing fingers |
| Placement | Target contacts the destination with no finger contact |
| Phase | Initial, contact, grasp, and placement anchors |
| Trajectory | Eight future end-effector waypoints over ten simulator frames at 20 Hz; current point excluded |
| Planning | Remaining actions from task roles and the current contact/grasp/placement state |

Single-image questions use the view with more visible target pixels. Cross-view
questions require target visibility in both views. Simulation provides geometry
and contact labels; no perception endpoint is required.

Localization families use normalized point outputs. Placement labels use the
contact and release criterion above. Planning validates the pick-and-place task roles in the instruction and
computes remaining actions from the last context state. Choice options are
shuffled deterministically by episode and family. The demo covers 39 family interfaces for this episode.

## Output

Results are saved in `output/robocasa_episode/`:

- Two MP4 videos at 1280×720, with 189 frames each.
- `frames/` and `ir/depth/`: sampled images and depth maps.
- `ir/episode_ir.json`: geometry, contacts, projections, visibility, and provenance.
- `ir/robocasa_vqa_targets.json`: typed targets, template substitutions, and temporal evidence.
- `robocasa_39_vqa.json`: 40 records across 39 families, including present/absent examples.
- `ir/robocasa_39_manifest.json`: family coverage and annotation definitions.
- `index.html`: searchable examples, image overlays, answers, and IR evidence.
- `rl_training/rl_vqa.json`: portable RL records, with images and a hash manifest.

To rebuild and verify VQA from an existing IR:

```bash
python -m vqa4vla.robocasa.compile_robocasa_39 --output output/robocasa_episode
python -m vqa4vla.robocasa.verify_robocasa_demo --output output/robocasa_episode
```
