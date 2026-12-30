#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import random
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from video_object_detection_mapper import common, vlm


DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "outputs" / "auto-sam3-mask-tracking-multitask-true"


# PROMPT_TEMPLATE = """
# You are selecting the best segmentation candidate for a robot manipulation target.

# Target object: {target_object}

# You will see the first frame first. The first frame is only reference context and is not a candidate.
# Then you will see {num_candidates} candidate overlay images in order:
# - image 2 is candidate 1
# - image 3 is candidate 2
# - image 4 is candidate 3
# Each candidate overlay has a green mask and red bounding box for one proposed object region.

# Choose exactly one candidate such that the bounding box and mask best match the target object itself without including other distractor objects.
# Return only valid JSON with this schema:
# {{
#   "selected_candidate": 1
# }}

# The selected_candidate must be an integer from 1 to {num_candidates}.
# """.strip()

PROMPT_TEMPLATE = """
You are selecting the best segmentation candidate for a robot manipulation target.

Target object: {target_object}

You will see the original initial frame first. The initial frame is only reference context and is not a candidate.
Then you will see {num_candidates} candidate images in order. Image 2 is candidate 1, image 3 is candidate 2, and so on.
Each candidate image has a red bounding box for one proposed target object region.

Choose exactly one candidate such that the bounding box best matches and covers the target object itself without including other distractor objects.
Return only valid JSON with this schema:
{{
  "selected_candidate": id
}}

The selected_candidate must be an integer from 1 to {num_candidates}.
""".strip()


TSV_FIELDS = [
    "episode_id",
    "status",
    "error",
    "target_object",
    "referring_expression",
    "selected_candidate_number",
    "selected_candidate_index",
    "selected_bbox_xyxy",
    "gt_bbox_xyxy",
    "vlm_iou",
    "siglip_selected_index",
    "siglip_selected_candidate_number",
    "siglip_bbox_xyxy",
    "siglip_iou",
    "iou_delta_vlm_minus_siglip",
    "seconds",
    "reason",
]


def build_client(args: argparse.Namespace) -> vlm.ChatJSONClient:
    return vlm.build_vllm_json_client(args)


def load_episode_payload(episode_dir: Path) -> dict[str, Any]:
    output_json = episode_dir / "video_object_detection.json"
    if not output_json.exists():
        raise FileNotFoundError(f"Missing episode output JSON: {output_json}")
    return json.loads(output_json.read_text(encoding="utf-8"))


def candidate_overlay_paths(episode_dir: Path, num_candidates: int) -> list[Path]:
    candidate_dir = episode_dir / "sam3_candidates"
    # paths = [candidate_dir / f"candidate_overlay_{idx:02d}.jpg" for idx in range(num_candidates)]
    paths = [candidate_dir / f"candidate_context_bbox_{idx:02d}.jpg" for idx in range(num_candidates)]
    # randomly shuffle candidate order to prevent bias, but keep track of original indices in the prompt and response parsing
    # random.shuffle(paths)
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing candidate overlays: {', '.join(str(path) for path in missing)}")
    return paths


def parse_selected_candidate(parsed: dict[str, Any], num_candidates: int) -> int:
    value = parsed.get("selected_candidate")
    if value is None:
        value = parsed.get("candidate")
    if value is None:
        value = parsed.get("candidate_id")
    try:
        selected = int(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"VLM did not return an integer selected_candidate: {parsed}") from exc
    if selected > num_candidates and 2 <= selected <= num_candidates + 1:
        selected -= 1
    if selected < 1 or selected > num_candidates:
        raise RuntimeError(f"selected_candidate out of range 1..{num_candidates}: {selected}")
    return selected


def siglip_selected_index(payload: dict[str, Any]) -> int | None:
    selected = ((payload.get("siglip_selection") or {}).get("selected_detection") or {}).get("index")
    if selected is None:
        return None
    try:
        return int(selected)
    except (TypeError, ValueError):
        return None


def first_frame_gt_bbox(payload: dict[str, Any]) -> list[float] | None:
    frame_context = payload.get("frame_context") or {}
    bbox = common.parse_box(frame_context.get("first_frame_gt_bbox_xyxy"))
    if bbox is not None:
        return bbox
    parquet_path = frame_context.get("parquet_path") or payload.get("parquet_path")
    if not parquet_path:
        return None
    gt_by_frame = common.load_ground_truth_boxes(Path(parquet_path), "frame_index", "annotation.object_box")
    first_idx = int(frame_context.get("first_video_frame_index") or 0)
    return gt_by_frame.get(first_idx)


def frame_size(payload: dict[str, Any], first_frame_path: Path) -> tuple[int, int]:
    frame_context = payload.get("frame_context") or {}
    width = frame_context.get("width")
    height = frame_context.get("height")
    if width and height:
        return int(width), int(height)
    from PIL import Image

    with Image.open(first_frame_path) as image:
        return image.width, image.height


def candidate_bbox_320(payload: dict[str, Any], candidate_index: int, width: int, height: int) -> list[float] | None:
    detections = ((payload.get("sam3_candidates") or {}).get("detections") or [])
    for detection in detections:
        try:
            index = int(detection.get("index"))
        except (TypeError, ValueError):
            continue
        if index == candidate_index:
            return common.scale_box(detection.get("bbox_from_mask"), width, height, 320, 180)
    return None


def iou_or_none(box: list[float] | None, gt: list[float] | None) -> float | None:
    if box is None or gt is None:
        return None
    return common.box_iou(box, gt)


def select_episode(client: vlm.ChatJSONClient, episode_dir: Path, num_candidates: int) -> dict[str, Any]:
    payload = load_episode_payload(episode_dir)
    target = payload.get("vlm_target") or {}
    target_object = str(target.get("target_object") or "").strip()
    referring_expression = str(target.get("referring_expression") or target_object).strip()
    if not target_object:
        raise RuntimeError(f"Missing target_object in {episode_dir / 'video_object_detection.json'}")

    first_frame_path = episode_dir / "first_frame.jpg"
    if not first_frame_path.exists():
        raise FileNotFoundError(f"Missing first frame: {first_frame_path}")
    candidate_paths = candidate_overlay_paths(episode_dir, num_candidates)
    prompt = PROMPT_TEMPLATE.format(
        target_object=target_object,
        referring_expression=referring_expression,
        num_candidates=num_candidates,
    )

    started = time.perf_counter()
    parsed, raw_content, reasoning = client.chat_json(prompt, [first_frame_path, *candidate_paths])
    seconds = time.perf_counter() - started
    selected_number = parse_selected_candidate(parsed, num_candidates)
    selected_index = selected_number - 1
    siglip_index = siglip_selected_index(payload)
    width, height = frame_size(payload, first_frame_path)
    gt_bbox = first_frame_gt_bbox(payload)
    selected_bbox = candidate_bbox_320(payload, selected_index, width, height)
    siglip_bbox = candidate_bbox_320(payload, siglip_index, width, height) if siglip_index is not None else None
    vlm_iou = iou_or_none(selected_bbox, gt_bbox)
    siglip_iou = iou_or_none(siglip_bbox, gt_bbox)
    reason = str(parsed.get("reason") or "").strip()
    return {
        "episode_id": episode_dir.name,
        "status": "ok",
        "error": "",
        "target_object": target_object,
        "referring_expression": referring_expression,
        "selected_candidate_number": selected_number,
        "selected_candidate_index": selected_index,
        "selected_bbox_xyxy": selected_bbox,
        "gt_bbox_xyxy": gt_bbox,
        "vlm_iou": vlm_iou,
        "reason": reason,
        "seconds": seconds,
        "siglip_selected_index": siglip_index,
        "siglip_selected_candidate_number": siglip_index + 1 if siglip_index is not None else None,
        "siglip_bbox_xyxy": siglip_bbox,
        "siglip_iou": siglip_iou,
        "iou_delta_vlm_minus_siglip": (vlm_iou - siglip_iou) if vlm_iou is not None and siglip_iou is not None else None,
        "candidate_overlay_paths": [str(path) for path in candidate_paths],
        "first_frame_path": str(first_frame_path),
        "raw_response": parsed,
        "raw_content": raw_content,
        "reasoning": reasoning,
    }


def tsv_record(record: dict[str, Any]) -> dict[str, Any]:
    row = {}
    for field in TSV_FIELDS:
        value = record.get(field, "")
        if isinstance(value, (list, dict)):
            value = json.dumps(value, ensure_ascii=False)
        row[field] = value
    return row


def episode_dirs(root: Path, pattern: str) -> list[Path]:
    dirs = sorted(path for path in root.glob(pattern) if path.is_dir())
    if not dirs:
        raise FileNotFoundError(f"No episode directories matched: {root / pattern}")
    return dirs


def summarize_iou(records: list[dict[str, Any]]) -> dict[str, Any]:
    pairs = []
    for record in records:
        if record.get("status") != "ok":
            continue
        vlm_iou = record.get("vlm_iou")
        siglip_iou = record.get("siglip_iou")
        if vlm_iou is None or siglip_iou is None:
            continue
        pairs.append((float(vlm_iou), float(siglip_iou)))
    if not pairs:
        return {
            "num_valid_iou_pairs": 0,
            "vlm_mean_iou": None,
            "siglip_mean_iou": None,
            "mean_iou_delta_vlm_minus_siglip": None,
            "vlm_better": 0,
            "vlm_worse": 0,
            "tie": 0,
        }
    vlm_values = [pair[0] for pair in pairs]
    siglip_values = [pair[1] for pair in pairs]
    deltas = [vlm_value - siglip_value for vlm_value, siglip_value in pairs]
    return {
        "num_valid_iou_pairs": len(pairs),
        "vlm_mean_iou": sum(vlm_values) / len(vlm_values),
        "siglip_mean_iou": sum(siglip_values) / len(siglip_values),
        "mean_iou_delta_vlm_minus_siglip": sum(deltas) / len(deltas),
        "vlm_better": sum(delta > 0 for delta in deltas),
        "vlm_worse": sum(delta < 0 for delta in deltas),
        "tie": sum(delta == 0 for delta in deltas),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Use a VLM to choose the best SAM3 candidate overlay per episode.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--pattern", default="episode_*")
    parser.add_argument("--num-candidates", type=int, default=3)
    parser.add_argument("--result-jsonl", type=Path)
    parser.add_argument("--result-tsv", type=Path)
    parser.add_argument("--stop-on-error", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--vlm-model", default=os.environ.get("MODEL_NAME", "auto"))
    parser.add_argument("--vllm-base-url", default=os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"))
    parser.add_argument("--vllm-api-key", default=os.environ.get("VLLM_API_KEY", "EMPTY"))
    parser.add_argument("--vlm-max-new-tokens", type=int, default=512)
    parser.add_argument("--vlm-temperature", type=float, default=0.0)
    parser.add_argument("--vlm-top-p", type=float, default=0.9)
    parser.add_argument("--vlm-top-k", type=int, default=20)
    parser.add_argument("--vlm-min-p", type=float, default=0.0)
    parser.add_argument("--vlm-presence-penalty", type=float, default=1.5)
    parser.add_argument("--vlm-repetition-penalty", type=float, default=1.0)
    parser.add_argument("--vlm-timeout", type=int, default=300)
    parser.add_argument("--print-raw-response", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    result_jsonl = args.result_jsonl or (args.output_root / "vlm_candidate_selection.jsonl")
    result_tsv = args.result_tsv or (args.output_root / "vlm_candidate_selection.tsv")
    client = build_client(args)

    with result_jsonl.open("w", encoding="utf-8") as jsonl_handle, result_tsv.open("w", encoding="utf-8", newline="") as tsv_handle:
        writer = csv.DictWriter(tsv_handle, fieldnames=TSV_FIELDS, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        tsv_handle.flush()
        records: list[dict[str, Any]] = []
        for episode_dir in episode_dirs(args.output_root, args.pattern):
            try:
                record = select_episode(client, episode_dir, args.num_candidates)
            except Exception as exc:
                if args.stop_on_error:
                    raise
                record = {"episode_id": episode_dir.name, "status": "error", "error": str(exc)}
            jsonl_handle.write(json.dumps(common.json_ready(record), ensure_ascii=False) + "\n")
            jsonl_handle.flush()
            writer.writerow(common.json_ready(tsv_record(record)))
            tsv_handle.flush()
            if record.get("status") == "ok":
                print(
                    f"[{record['episode_id']}] vlm candidate {record['selected_candidate_number']} "
                    f"iou={record.get('vlm_iou')} | "
                    f"siglip candidate {record.get('siglip_selected_candidate_number')} "
                    f"iou={record.get('siglip_iou')}"
                )
            else:
                print(f"[{episode_dir.name}] error: {record.get('error')}")
            records.append(record)

    summary = summarize_iou(records)
    summary_path = result_jsonl.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(common.json_ready(summary), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        "VLM vs SigLIP IoU summary: "
        f"valid={summary['num_valid_iou_pairs']} "
        f"vlm_mean_iou={summary['vlm_mean_iou']} "
        f"siglip_mean_iou={summary['siglip_mean_iou']} "
        f"mean_delta={summary['mean_iou_delta_vlm_minus_siglip']} "
        f"vlm_better={summary['vlm_better']} "
        f"vlm_worse={summary['vlm_worse']} "
        f"tie={summary['tie']}"
    )
    print(f"Wrote VLM candidate JSONL: {result_jsonl}")
    print(f"Wrote VLM candidate TSV: {result_tsv}")
    print(f"Wrote VLM candidate summary: {summary_path}")


if __name__ == "__main__":
    main()
