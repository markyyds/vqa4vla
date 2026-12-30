#!/usr/bin/env python3
"""Build DROID episode IR and VQA with the object and gripper operators."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from vqa4vla.geometry import (
    intersection,
    normalized_center,
    overlap_ratio,
    point_spec,
)
from vqa4vla.semantic_labels import ground_final_target
from vqa4vla.task_ir import render_file, target_item, write_targets
from vqa4vla.vqa_templates import POINT_OUTPUT


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def read_instruction(path):
    row = pq.read_table(path).to_pylist()[0]
    for key in (
        "other_information.language_instruction_2",
        "other_information.language_instruction_3",
        "annotation.instruction_add",
    ):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip(), key
    raise ValueError(f"No task instruction in {path}")


def phase_ir(path, episode_index, output):
    table = pq.read_table(
        path,
        columns=["frame_index", "episode_index", "observation.state.gripper_position"],
    )
    table = table.filter(pc.equal(table["episode_index"], episode_index))
    rows = sorted(table.to_pylist(), key=lambda x: x["frame_index"])
    if len(rows) < 4:
        raise ValueError(
            f"Expected at least four state rows for episode {episode_index}"
        )
    values = np.asarray(
        [r["observation.state.gripper_position"] for r in rows], dtype=float
    )
    if values.ndim > 1:
        values = np.linalg.norm(values, axis=1)
    lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    normalized = (values - lo) / (hi - lo + 1e-8)
    width = min(9, len(rows))
    smoothed = np.convolve(normalized, np.ones(width) / width, mode="same")
    anchor = int(rows[int(np.nanargmin(smoothed))]["frame_index"])
    result = {
        "operator": "gripper_signal_phase_anchor",
        "source": str(path),
        "state_frame_count": len(rows),
        "state_start": int(rows[0]["frame_index"]),
        "state_end": int(rows[-1]["frame_index"]),
        "minimum_smoothed_gripper_frame": anchor,
        "interpretation": "gripper-signal sampling anchor",
    }
    write_json(output, result)
    return result


def sample_views(raw_dir, output, count=None):
    videos = sorted(raw_dir.glob("*.mp4"))
    if len(videos) < 2:
        raise ValueError("Cross-view demo needs at least two raw camera videos")
    sampled = {}
    for video in videos:
        cap = cv2.VideoCapture(str(video))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
        if frame_count < 4 or (count is not None and frame_count < count):
            raise ValueError(f"Too few frames in {video}")
        indices = (
            list(range(frame_count))
            if count is None
            else np.linspace(0, frame_count - 1, count).round().astype(int).tolist()
        )
        frames = []
        view_dir = output / video.stem
        view_dir.mkdir(parents=True, exist_ok=True)
        for slot, index in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Could not read {video} frame {index}")
            image_path = view_dir / f"frame_{slot:02d}.jpg"
            if not cv2.imwrite(str(image_path), frame):
                raise RuntimeError(f"Could not write {image_path}")
            frames.append(frame)
        cap.release()
        height, width = frames[0].shape[:2]
        clip_path = view_dir / "sampled.mp4"
        writer = cv2.VideoWriter(
            str(clip_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps if count is None else 2.0,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not open {clip_path} for writing")
        for frame in frames:
            writer.write(frame)
        writer.release()
        sampled[video.stem] = {
            "source_video": str(video),
            "source_frame_count": frame_count,
            "source_fps": fps,
            "frame_indices": indices,
            "sampled_video": str(clip_path),
            "images": [
                str(view_dir / f"frame_{i:02d}.jpg") for i in range(len(indices))
            ],
            "image_size": {"width": width, "height": height},
        }
    return sampled


def run_operator(command, env, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        result = subprocess.run(
            command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
        )
    if result.returncode:
        raise RuntimeError(f"Operator failed ({result.returncode}); see {log_path}")


def perception_ir(args, sampled, output):
    view = args.primary_view or sorted(sampled)[0]
    if view not in sampled:
        raise ValueError(f"Unknown primary view {view}; available: {sorted(sampled)}")
    inputs = output / "operator_input"
    inputs.mkdir(parents=True, exist_ok=True)
    video = inputs / f"{args.episode_id}.mp4"
    parquet = inputs / f"{args.episode_id}.parquet"
    for link, target in (
        (video, Path(sampled[view]["sampled_video"])),
        (parquet, args.metadata.resolve()),
    ):
        if link.is_symlink():
            link.unlink()
        elif link.exists():
            raise FileExistsError(
                f"Refusing to replace non-symlink operator input: {link}"
            )
        link.symlink_to(target)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.gpu
    env["TMPDIR"] = str(output / "tmp")
    Path(env["TMPDIR"]).mkdir(exist_ok=True)
    env["PYTHONPATH"] = args.object_pythonpath
    object_root = output / "object_operator"
    object_command = [
        sys.executable,
        str(args.object_operator),
        "--test-data",
        str(inputs),
        "--pattern",
        f"{args.episode_id}.parquet",
        "--output-root",
        str(object_root),
        "--vlm-model",
        args.vlm_model,
        "--vllm-base-url",
        args.vlm_url,
        "--run-tracking",
        "--stop-on-error",
    ]
    print("Running object localization and tracking IR operator", flush=True)
    run_operator(object_command, env, output / "logs" / "object.log")
    object_file = object_root / args.episode_id / "video_object_detection_new.json"
    tracking_file = object_root / args.episode_id / "video_object_tracking.json"
    env["PYTHONPATH"] = args.gripper_pythonpath
    gripper_root = output / "gripper_operator"
    gripper_command = [
        sys.executable,
        str(args.gripper_operator),
        "--test-data",
        str(inputs),
        "--pattern",
        f"{args.episode_id}.parquet",
        "--output-dir",
        str(gripper_root),
        "--vlm-model",
        args.vlm_model,
        "--vllm-base-url",
        args.vlm_url,
        "--stop-on-error",
    ]
    print("Running gripper localization and tracking IR operator", flush=True)
    run_operator(gripper_command, env, output / "logs" / "gripper.log")
    gripper_file = gripper_root / args.episode_id / "video_gripper_detection.json"
    for path in (object_file, tracking_file, gripper_file):
        if not path.is_file():
            raise FileNotFoundError(f"Operator did not produce {path}")
    obj = json.loads(object_file.read_text())
    tracking = json.loads(tracking_file.read_text())
    gripper = json.loads(gripper_file.read_text())
    if obj.get("status") != "ok" or gripper.get("status") != "ok":
        raise RuntimeError("A perception operator returned non-ok status")
    return (
        view,
        obj,
        tracking,
        gripper,
        [str(p) for p in (object_file, tracking_file, gripper_file)],
    )


def record(episode, family, images, question, spec, source, output):
    rel_images = [str(Path(p).relative_to(output)) for p in images]
    return target_item(
        f"{episode}__{family}",
        rel_images,
        question,
        spec,
        {
            "episode_id": episode,
            "family": family,
            "source_dataset": "DROID",
            "label_source": source,
            "demo_source": "raw episode and executed IR operators",
            "build_version": "episode-demo-v4",
            "generation": {"generator": "scripted_from_model_ir", "rule": source},
        },
    )


def compile_vqa(
    episode,
    instruction,
    sampled,
    view,
    obj,
    tracking,
    gripper,
    output,
    model=None,
    endpoint=None,
):
    primary = sampled[view]
    images = primary["images"]
    size = primary["image_size"]
    target = obj["vlm_target_object"]["target_object"]
    point = obj["vlm_pointing"]["point_1000"]
    if isinstance(point, dict):
        point = [point["x"], point["y"]]
    point = [int(round(x)) for x in point]
    rows = [
        record(
            episode,
            "object_reference",
            [images[0]],
            f"Point to the visible {target}. " + POINT_OUTPUT,
            point_spec(point),
            "VLM pointing and SAM3 object selection",
            output,
        )
    ]
    objects = {
        int(x["frame_index"]): x["bbox_xyxy"]
        for x in tracking["frames"]
        if x.get("bbox_xyxy")
    }
    grippers = {
        int(x["frame_index"]): x["bbox_xyxy"]
        for x in gripper["tracking"]["frames"]
        if x.get("bbox_xyxy")
    }
    shared = sorted(set(objects) & set(grippers) & set(range(len(images))))
    if not shared:
        raise ValueError("No jointly tracked object/gripper frame")
    contact_frame = max(shared, key=lambda i: overlap_ratio(objects[i], grippers[i]))
    ratio = overlap_ratio(objects[contact_frame], grippers[contact_frame])
    if ratio < 0.05:
        raise ValueError(f"No convincing object/gripper overlap (max={ratio:.3f})")
    contact_box = intersection(objects[contact_frame], grippers[contact_frame])
    contact_point = normalized_center(contact_box, size["width"], size["height"])
    contact_label = "B" if ratio >= 0.05 else "A"
    choice = {
        "type": "choice",
        "correct_label": contact_label,
        "labels": ["A", "B"],
        "strict_schema": {"kind": "choice_label", "labels": ["A", "B"]},
    }
    rows.append(
        record(
            episode,
            "ContactDecide",
            [images[contact_frame]],
            f'For "{instruction}", is the gripper visibly contacting the {target}? (A) No (B) Yes. Answer with the option letter.',
            choice,
            f"object/gripper box overlap={ratio:.3f}",
            output,
        )
    )
    rows.append(
        record(
            episode,
            "demonstrated_contact_affordance",
            [images[contact_frame]],
            f'Given the task "{instruction}", point to the demonstrated interaction target. '
            + POINT_OUTPUT,
            point_spec(contact_point),
            "object/gripper intersection box center",
            output,
        )
    )
    last = max(objects)
    if last >= len(images):
        raise ValueError("Object track frame index exceeds sampled clip")
    final_grounding = ground_final_target(output, sampled, target, model, endpoint)
    destination = final_grounding["point"]
    rows.append(
        record(
            episode,
            "destination_point",
            [final_grounding["image"]],
            f"Point to the demonstrated final location of the {target}. "
            + POINT_OUTPUT,
            point_spec(destination),
            "VLM relocalization in final multi-view images",
            output,
        )
    )
    second = next(v for v in sorted(sampled) if v != view)
    # Pair synchronized source frames for cross-view alignment.
    other = sampled[second]
    if other["frame_indices"] != primary["frame_indices"]:
        raise ValueError(
            "Camera sample frame indices differ; cannot label synchronized views"
        )
    early, late = 1, len(images) - 1
    candidate_indices = [early, late]
    matches = [
        i
        for i, candidate in enumerate(candidate_indices)
        if other["frame_indices"][candidate] == primary["frame_indices"][late]
    ]
    if len(matches) != 1:
        raise ValueError("Cross-view alignment needs exactly one supported match")
    cv_label = chr(65 + matches[0])
    cv_spec = {
        "type": "choice",
        "correct_label": cv_label,
        "labels": ["A", "B"],
        "strict_schema": {"kind": "choice_label", "labels": ["A", "B"]},
    }
    cv_images = [images[late], *[other["images"][i] for i in candidate_indices]]
    rows.append(
        record(
            episode,
            "multi_view_temporal_alignment",
            cv_images,
            "Image 1 is from camera A. Which candidate from camera B shows the same point "
            "in the episode? (A) Image 2 (B) Image 3. Answer A or B.",
            cv_spec,
            "synchronized source-video frame indices",
            output,
        )
    )
    return rows, {
        "contact_sample_index": contact_frame,
        "contact_overlap_ratio": ratio,
        "destination_sample_index": final_grounding["sample_index"],
        "final_target_grounding": final_grounding,
        "secondary_view": second,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--raw-dir",
        type=Path,
        required=True,
        help="One episode directory containing camera MP4s",
    )
    ap.add_argument(
        "--metadata", type=Path, required=True, help="Episode instruction parquet"
    )
    ap.add_argument(
        "--state-parquet",
        type=Path,
        required=True,
        help="Raw state parquet with gripper position",
    )
    ap.add_argument("--episode-id", default="full_001535")
    ap.add_argument("--episode-index", type=int, default=1535)
    ap.add_argument("--primary-view", default="24013089")
    ap.add_argument("--output", type=Path, default=Path("output/raw_episode"))
    ap.add_argument("--object-operator", type=Path, required=True)
    ap.add_argument("--gripper-operator", type=Path, required=True)
    ap.add_argument("--object-pythonpath", default="")
    ap.add_argument("--gripper-pythonpath", default="")
    ap.add_argument("--vlm-model", required=True)
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--gpu", default="0")
    args = ap.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    instruction, instruction_key = read_instruction(args.metadata)
    phase = phase_ir(
        args.state_parquet, args.episode_index, args.output / "ir" / "phase_anchor.json"
    )
    sampled = sample_views(args.raw_dir, args.output / "sampled_views")
    write_json(
        args.output / "ir" / "sampling.json",
        {
            "operator": "synchronized_full_episode_frames",
            "views": sampled,
            "state_to_video_alignment": "separate time axes; sampling uses each video's frame count",
            "state_frame_count": phase["state_frame_count"],
        },
    )
    view, obj, tracking, gripper, operator_files = perception_ir(
        args, sampled, args.output
    )
    rows, geometry = compile_vqa(
        args.episode_id,
        instruction,
        sampled,
        view,
        obj,
        tracking,
        gripper,
        args.output,
        args.vlm_model,
        args.vlm_url,
    )
    ir = {
        "episode_id": args.episode_id,
        "instruction": instruction,
        "instruction_source_column": instruction_key,
        "phase": phase,
        "primary_view": view,
        "sampled_views": sampled,
        "object_operator_outputs": operator_files[:2],
        "gripper_operator_output": operator_files[2],
        "geometry": geometry,
        "vqa_families": [r["metadata"]["family"] for r in rows],
    }
    write_json(args.output / "ir" / "episode_ir.json", ir)
    task_path = write_targets(args.output, rows, "initial_vqa_targets.json")
    rows = render_file(task_path)
    write_json(args.output / "vqa.json", rows)
    for row in rows:
        assert row["messages"][0]["content"].count("<image>") == len(row["images"])
        assert all((args.output / p).is_file() for p in row["images"])
    print(
        f"{args.episode_id}: raw episode -> {len(sampled)} sampled views -> "
        f"phase/object/gripper/geometry IR -> {len(rows)} VQA records"
    )
    print(f"Output: {args.output / 'vqa.json'}")


if __name__ == "__main__":
    main()
