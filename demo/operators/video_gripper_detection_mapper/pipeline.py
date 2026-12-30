#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from video_object_detection_mapper import common, run_sam3_text_candidates, run_vlm_candidate_selector, sam3_tracking, vlm


DEFAULT_TEST_DATA = PROJECT_ROOT / "test_data"
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "outputs"
DEFAULT_SAM3_MODEL = "facebook/sam3"


GRIPPER_VLM_SELECTION_PROMPT = """
You are selecting the best segmentation candidate for a robot end-effector.

You will see the original frame first. It is only reference context and is not a candidate.
Then you will see {num_candidates} candidate images in order. Image 2 is candidate 1, image 3 is candidate 2, and so on.
Each candidate image has a red bounding box for one proposed robot end-effector region.

Choose exactly one candidate such that the bounding box best matches and covers the full robot end-effector.
Return only valid JSON with this schema:
{{
  "selected_candidate": id
}}

The selected_candidate must be an integer from 1 to {num_candidates}.
""".strip()


class RuntimeContext:
    def __init__(self, args: argparse.Namespace):
        self.np, self.torch, self.imageio, self.Image, self.ImageDraw = common.load_common_modules()
        self.device = common.auto_device(self.torch, args.device)
        self._vlm_client = None
        self._sam3_text = None
        self._sam3_video = None

    def vlm_client(self, args: argparse.Namespace):
        if self._vlm_client is None:
            self._vlm_client = vlm.build_vllm_json_client(args)
        return self._vlm_client

    def sam3_text(self, args: argparse.Namespace):
        key = (args.sam3_text_model, args.sam3_text_cache_dir, args.sam3_text_torch_dtype, self.device)
        if self._sam3_text is None or self._sam3_text[0] != key:
            model, processor, model_dir = run_sam3_text_candidates.load_sam3(
                args.sam3_text_model,
                args.sam3_text_cache_dir,
                self.torch,
                self.device,
                args.sam3_text_torch_dtype,
            )
            self._sam3_text = (key, model, processor, model_dir)
        return self._sam3_text[1], self._sam3_text[2], self._sam3_text[3]

    def sam3_video(self, args: argparse.Namespace):
        key = (args.sam3_video_model, args.sam3_video_cache_dir, args.sam3_video_torch_dtype, self.device)
        if self._sam3_video is None or self._sam3_video[0] != key:
            model, processor, metadata = sam3_tracking.load_video_tracker(args, self.torch, self.device)
            self._sam3_video = (key, model, processor, metadata)
        return self._sam3_video[1], self._sam3_video[2], self._sam3_video[3]


def print_timer(stage: str, seconds: float, note: str | None = None) -> None:
    suffix = f" ({note})" if note else ""
    print(f"[timer] {stage}: {seconds:.3f}s{suffix}", flush=True)


def safe_name(value: str) -> str:
    safe = []
    for char in str(value):
        if char.isalnum() or char in ("-", "_", "."):
            safe.append(char)
        else:
            safe.append("_")
    return "".join(safe).strip("_") or "none"


def default_output_dir(vlm_model: str) -> Path:
    return DEFAULT_OUTPUT_ROOT / safe_name(vlm_model)


def video_frame_count(imageio, video_path: Path) -> int | None:
    return common.video_frame_count(imageio, video_path)


def save_context_frames(args: argparse.Namespace, context: RuntimeContext) -> tuple[Path, Path, int, int, int, int]:
    first_frame = common.read_video_frame(context.imageio, args.video, args.first_video_frame_index)
    frame_height, frame_width = first_frame.shape[:2]
    count = video_frame_count(context.imageio, args.video)
    last_idx = args.last_video_frame_index if args.last_video_frame_index >= 0 else (count - 1 if count else args.first_video_frame_index)
    last_frame = common.read_video_frame(context.imageio, args.video, last_idx)
    first_path = args.output_dir / "first_frame.jpg"
    last_path = args.output_dir / "last_frame.jpg"
    common.save_rgb_image(context.Image, first_frame, first_path)
    common.save_rgb_image(context.Image, last_frame, last_path)
    return first_path, last_path, frame_width, frame_height, args.first_video_frame_index, int(last_idx)


def bbox_center(bbox: list[float] | None) -> list[float]:
    if bbox is None:
        return [0.0, 0.0]
    return [(float(bbox[0]) + float(bbox[2])) / 2.0, (float(bbox[1]) + float(bbox[3])) / 2.0]


def generate_text_candidates(
    args: argparse.Namespace,
    context: RuntimeContext,
    anchor_image,
    output_dir: Path,
) -> tuple[list[Any], list[dict[str, Any]], dict[str, Any], str]:
    model, processor, model_dir = context.sam3_text(args)
    processed, metadata = run_sam3_text_candidates.run_sam3_text(
        context.np,
        context.torch,
        model,
        processor,
        anchor_image,
        args.text_prompt,
        context.device,
        args.sam3_text_score_threshold,
        args.sam3_text_mask_threshold,
    )
    candidates = run_sam3_text_candidates.processed_to_candidates(context.np, context.torch, processed)
    candidates = sorted(
        candidates,
        key=lambda item: item.get("score") if item.get("score") is not None else float("-inf"),
        reverse=True,
    )
    masks = [candidate["mask"] for candidate in candidates]
    save_args = argparse.Namespace(max_candidates=args.max_candidates, crop_padding=args.crop_padding)
    payload_detections = run_sam3_text_candidates.save_candidates(
        save_args,
        context.Image,
        context.ImageDraw,
        context.np,
        anchor_image,
        candidates,
        output_dir,
    )
    candidate_dir = output_dir / "sam3_text_candidates"
    gripper_candidate_dir = output_dir / "sam3_candidates"
    gripper_candidate_dir.mkdir(parents=True, exist_ok=True)

    final_masks = []
    final_detections = []
    for detection in payload_detections:
        rank_idx = int(detection["index"])
        source_idx = int(detection.get("source_index", rank_idx))
        if source_idx >= len(masks):
            continue
        mask = masks[source_idx]
        bbox = detection.get("bbox_from_mask")
        mask_path = gripper_candidate_dir / f"candidate_mask_{rank_idx:02d}.png"
        overlay_path = gripper_candidate_dir / f"candidate_overlay_{rank_idx:02d}.jpg"
        context_bbox_path = gripper_candidate_dir / f"candidate_context_bbox_{rank_idx:02d}.jpg"
        common.save_mask_png(context.Image, context.np, mask, mask_path)
        common.save_overlay(context.Image, context.ImageDraw, context.np, anchor_image, mask, None, bbox, overlay_path)
        saved_context_path = common.save_bbox_context_crop(
            context.ImageDraw,
            anchor_image,
            bbox,
            context_bbox_path,
            crop_padding=args.crop_padding,
        )
        final_detection = dict(detection)
        final_detection.update(
            {
                "source": "sam3_text",
                "text_prompt": args.text_prompt,
                "mask_path": str(mask_path),
                "overlay_path": str(overlay_path),
                "context_bbox_path": saved_context_path,
                "raw_text_candidate_dir": str(candidate_dir),
            }
        )
        final_masks.append(mask)
        final_detections.append(final_detection)
    metadata["model_dir"] = str(model_dir)
    return final_masks, final_detections, metadata, str(model_dir)


def save_bbox_only_candidate_images(
    args: argparse.Namespace,
    context: RuntimeContext,
    anchor_image,
    detections: list[dict[str, Any]],
    output_root: Path,
) -> list[dict[str, Any]]:
    output_dir = output_root / "vlm_selector_candidates"
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = detections[: args.vlm_selector_max_candidates]
    result = []
    for rank_idx, detection in enumerate(selected):
        bbox = detection.get("bbox_from_mask")
        image = anchor_image.copy()
        if bbox is not None:
            draw = context.ImageDraw.Draw(image)
            draw.rectangle(tuple(bbox), outline="red", width=4)
            label = f"candidate {rank_idx + 1}"
            text_xy = (max(0, int(bbox[0])), max(0, int(bbox[1]) - 22))
            draw.rectangle((text_xy[0], text_xy[1], text_xy[0] + 112, text_xy[1] + 20), fill="black")
            draw.text((text_xy[0] + 4, text_xy[1] + 3), label, fill="red")
        path = output_dir / f"candidate_bbox_only_{rank_idx:02d}.jpg"
        image.save(path)
        item = dict(detection)
        item["index"] = rank_idx
        item["original_candidate_index"] = detection.get("index")
        item["vlm_selector_bbox_only_path"] = str(path)
        result.append(item)
    return result


def select_candidate_with_vlm(
    args: argparse.Namespace,
    context: RuntimeContext,
    first_frame_path: Path,
    detections: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidate_paths = []
    for detection in detections:
        candidate_path = detection.get("vlm_selector_bbox_only_path") or detection.get("overlay_path")
        if not candidate_path:
            raise RuntimeError(f"Candidate {detection.get('index')} has no candidate image path.")
        path = Path(candidate_path)
        if not path.exists():
            raise FileNotFoundError(f"Missing candidate image: {path}")
        candidate_paths.append(path)
    if not candidate_paths:
        raise RuntimeError("No SAM3 text candidates were generated.")

    prompt = GRIPPER_VLM_SELECTION_PROMPT.format(
        num_candidates=len(candidate_paths),
    )
    parsed, raw_content, reasoning = context.vlm_client(args).chat_json(prompt, [first_frame_path, *candidate_paths])
    print(f"[vlm_candidate_selector] parsed: {json.dumps(common.json_ready(parsed), ensure_ascii=False)}", flush=True)
    if reasoning:
        print(f"[vlm_candidate_selector] reasoning: {reasoning}", flush=True)
    if args.print_raw_response:
        print(f"[vlm_candidate_selector] raw_content: {raw_content}", flush=True)
    selected_number = run_vlm_candidate_selector.parse_selected_candidate(parsed, len(candidate_paths))
    selected_idx = selected_number - 1
    rankings = []
    for rank, detection in enumerate(detections, start=1):
        candidate = dict(detection)
        candidate["vlm_rank"] = rank
        candidate["vlm_selected"] = int(candidate["index"]) == selected_idx
        rankings.append(candidate)
    selected_detection = dict(detections[selected_idx])
    selected_detection.update(
        {
            "vlm_selected_candidate_number": selected_number,
            "vlm_reason": str(parsed.get("reason") or "").strip(),
            "vlm_raw_response": parsed,
            "vlm_raw_content": raw_content,
            "vlm_reasoning": reasoning,
            "vlm_candidate_image_paths": [str(path) for path in candidate_paths],
        }
    )
    return rankings, selected_detection


def materialize_tracking_outputs(args: argparse.Namespace, context: RuntimeContext, frame_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output_frames = []
    mask_dir = args.output_dir / "tracking_masks"
    bbox_dir = args.output_dir / "tracking_bboxes"
    reader = None
    if args.save_tracking_bbox_images:
        bbox_dir.mkdir(parents=True, exist_ok=True)
        reader = context.imageio.get_reader(str(args.video))
    try:
        for record in frame_records:
            frame_idx = int(record["frame_index"])
            bbox = record.get("bbox_xyxy")
            output_record = {"frame_index": frame_idx, "bbox_xyxy": bbox}
            if args.save_tracking_masks:
                mask_path = mask_dir / f"frame_{frame_idx:06d}_mask.png"
                common.save_mask_png(context.Image, context.np, record["mask"], mask_path)
                output_record["mask_path"] = str(mask_path)
            if reader is not None:
                try:
                    image = context.Image.fromarray(reader.get_data(frame_idx)).convert("RGB")
                    if bbox is not None:
                        draw = context.ImageDraw.Draw(image)
                        draw.rectangle(tuple(bbox), outline="red", width=3)
                    image_path = bbox_dir / f"frame_{frame_idx:06d}_bbox.jpg"
                    image.save(image_path)
                    output_record["bbox_image_path"] = str(image_path)
                except Exception:
                    pass
            output_frames.append(output_record)
    finally:
        if reader is not None:
            reader.close()
    return output_frames


def save_tracking_bbox_video(args: argparse.Namespace, context: RuntimeContext, tracking_frames: list[dict[str, Any]]) -> str | None:
    if not args.save_tracking_bbox_video or not tracking_frames:
        return None
    bbox_by_frame = {
        int(record["frame_index"]): common.parse_box(record.get("bbox_xyxy"))
        for record in tracking_frames
        if record.get("bbox_xyxy") is not None
    }
    if not bbox_by_frame:
        return None
    output_path = args.output_dir / "tracking_bbox_video.mp4"
    reader = context.imageio.get_reader(str(args.video))
    writer = None
    try:
        try:
            fps = float(reader.get_meta_data().get("fps") or args.visualization_fps)
        except Exception:
            fps = float(args.visualization_fps)
        writer = context.imageio.get_writer(str(output_path), fps=fps, codec="libx264", quality=8)
        for frame_idx, frame in enumerate(reader):
            image = context.Image.fromarray(frame).convert("RGB")
            bbox = bbox_by_frame.get(frame_idx)
            if bbox is not None:
                draw = context.ImageDraw.Draw(image)
                draw.rectangle(tuple(bbox), outline="red", width=4)
                draw.text((max(0, bbox[0]), max(0, bbox[1] - 18)), f"gripper {frame_idx}", fill="red")
            writer.append_data(context.np.asarray(image))
    finally:
        reader.close()
        if writer is not None:
            writer.close()
    return str(output_path)


def run_pipeline(args: argparse.Namespace, context: RuntimeContext | None = None) -> dict[str, Any]:
    context = context or RuntimeContext(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    timing: dict[str, float] = {}

    started = time.perf_counter()
    first_frame_path, last_frame_path, frame_width, frame_height, first_idx, last_idx = save_context_frames(args, context)
    timing["context_frames_seconds"] = time.perf_counter() - started
    print_timer("context_frames", timing["context_frames_seconds"])

    anchor_idx = int(last_idx)
    anchor_frame_path = args.output_dir / "anchor_frame.jpg"
    anchor_image = context.Image.open(last_frame_path).convert("RGB")
    anchor_image.save(anchor_frame_path)

    started = time.perf_counter()
    masks, detections, text_metadata, sam3_text_model_dir = generate_text_candidates(args, context, anchor_image, args.output_dir)
    timing["sam3_text_candidate_seconds"] = time.perf_counter() - started
    print_timer("sam3_text_candidate", timing["sam3_text_candidate_seconds"])

    started = time.perf_counter()
    vlm_selector_detections = save_bbox_only_candidate_images(args, context, anchor_image, detections, args.output_dir)
    candidate_rankings, selected_detection = select_candidate_with_vlm(args, context, anchor_frame_path, vlm_selector_detections)
    timing["vlm_candidate_selector_seconds"] = time.perf_counter() - started
    print_timer("vlm_candidate_selector", timing["vlm_candidate_selector_seconds"])

    anchor_image = context.Image.open(anchor_frame_path).convert("RGB")
    selected_idx = int(selected_detection.get("original_candidate_index", selected_detection["index"]))
    if selected_idx < 0 or selected_idx >= len(masks):
        raise RuntimeError(f"Selected candidate index out of range: {selected_idx}")
    selected_mask = masks[selected_idx]
    selected_bbox = selected_detection.get("bbox_from_mask")
    selected_mask_path = args.output_dir / "selected_mask.png"
    selected_overlay_path = args.output_dir / "selected_overlay.jpg"
    common.save_mask_png(context.Image, context.np, selected_mask, selected_mask_path)
    common.save_overlay(context.Image, context.ImageDraw, context.np, anchor_image, selected_mask, None, selected_bbox, selected_overlay_path)
    selected_detection["selected_mask_path"] = str(selected_mask_path)
    selected_detection["selected_overlay_path"] = str(selected_overlay_path)

    tracking_payload = None
    if args.run_tracking:
        started = time.perf_counter()
        sam3_video_model, sam3_video_processor, sam3_video_metadata = context.sam3_video(args)
        print_timer("sam3_video_load", time.perf_counter() - started)
        started = time.perf_counter()
        frame_records, tracking_metadata = sam3_tracking.track_video(
            context.np,
            context.torch,
            sam3_video_model,
            sam3_video_processor,
            args.video,
            selected_bbox,
            selected_mask,
            bbox_center(selected_bbox),
            frame_width,
            frame_height,
            args.sam3_video_obj_id,
            context.device,
            args.sam3_video_torch_dtype,
            args.sam3_video_binarize,
            args.sam3_video_prompt_type,
            prompt_frame_idx=anchor_idx,
            reverse=args.tracking_reverse,
        )
        tracking_frames = materialize_tracking_outputs(args, context, frame_records)
        tracking_bbox_video_path = save_tracking_bbox_video(args, context, tracking_frames)
        timing["sam3_tracking_seconds"] = time.perf_counter() - started
        print_timer("sam3_tracking", timing["sam3_tracking_seconds"])
        tracking_payload = {
            **sam3_video_metadata,
            **tracking_metadata,
            "num_frames": len(tracking_frames),
            "frames": tracking_frames,
            "bbox_video_path": tracking_bbox_video_path,
        }
    else:
        timing["sam3_tracking_seconds"] = 0.0
        print_timer("sam3_tracking", 0.0, "disabled")

    timing["total_model_seconds"] = sum(timing.values())
    print_timer("total_model", timing["total_model_seconds"])
    payload = {
        "status": "ok",
        "video_path": str(args.video),
        "parquet_path": str(args.parquet) if args.parquet else None,
        "frame_context": {
            "first_frame_path": str(first_frame_path),
            "last_frame_path": str(last_frame_path),
            "anchor_frame_path": str(anchor_frame_path),
            "anchor_strategy": "last",
            "anchor_frame_index": anchor_idx,
            "first_video_frame_index": first_idx,
            "last_video_frame_index": last_idx,
            "width": frame_width,
            "height": frame_height,
        },
        "text_prompt": args.text_prompt,
        "sam3_text_candidates": {
            "model": args.sam3_text_model,
            "model_dir": sam3_text_model_dir,
            "score_threshold": args.sam3_text_score_threshold,
            "mask_threshold": args.sam3_text_mask_threshold,
            "max_candidates": args.max_candidates,
            "prompt_metadata": text_metadata,
            "detections": detections,
        },
        "candidate_selection": {
            "selector": "vlm",
            "model": args.vlm_model,
            "max_candidates": args.vlm_selector_max_candidates,
            "candidate_image_type": "bbox_only_overlay",
            "candidate_rankings": candidate_rankings,
            "selected_detection": selected_detection,
        },
        "selected_bbox_xyxy": selected_bbox,
        "tracking": tracking_payload,
        "timing_seconds": timing,
    }
    output_json = args.output_dir / "video_gripper_detection.json"
    output_json.write_text(json.dumps(common.json_ready(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote gripper detection output: {output_json}")
    print(f"Selected gripper bbox: {selected_bbox}")
    return {"output_json": output_json, "payload": payload}


SUMMARY_FIELDS = [
    "episode_id",
    "status",
    "error",
    "selected_bbox_xyxy",
    "num_candidates",
    "vlm_selected_candidate_number",
    "context_frames_seconds",
    "sam3_text_candidate_seconds",
    "vlm_candidate_selector_seconds",
    "sam3_tracking_seconds",
    "total_model_seconds",
    "output_json",
    "bbox_video_path",
]


def summary_record(episode_id: str, status: str, payload: dict[str, Any] | None = None, output_json: Path | None = None, error: str | None = None) -> dict[str, Any]:
    record = {field: "" for field in SUMMARY_FIELDS}
    record["episode_id"] = episode_id
    record["status"] = status
    record["error"] = error or ""
    if payload is None:
        return record
    timing = payload.get("timing_seconds") or {}
    selected = ((payload.get("candidate_selection") or {}).get("selected_detection") or {})
    record["selected_bbox_xyxy"] = json.dumps(payload.get("selected_bbox_xyxy"), ensure_ascii=False)
    record["num_candidates"] = len(((payload.get("sam3_text_candidates") or {}).get("detections") or []))
    record["vlm_selected_candidate_number"] = selected.get("vlm_selected_candidate_number", "")
    for key in (
        "context_frames_seconds",
        "sam3_text_candidate_seconds",
        "vlm_candidate_selector_seconds",
        "sam3_tracking_seconds",
        "total_model_seconds",
    ):
        record[key] = timing.get(key, "")
    record["output_json"] = str(output_json) if output_json else ""
    record["bbox_video_path"] = ((payload.get("tracking") or {}).get("bbox_video_path") or "")
    return record


def episode_args(base_args: argparse.Namespace, parquet_path: Path, output_root: Path) -> argparse.Namespace:
    args = argparse.Namespace(**vars(base_args))
    args.parquet = parquet_path
    args.video = parquet_path.with_suffix(".mp4")
    args.output_dir = output_root / parquet_path.stem
    return args


def run_batch(args: argparse.Namespace) -> None:
    if args.single_episode:
        if args.output_dir is None:
            args.output_dir = default_output_dir(args.vlm_model)
        run_pipeline(args)
        return

    output_root = args.output_dir or default_output_dir(args.vlm_model)
    output_root.mkdir(parents=True, exist_ok=True)
    parquets = sorted(args.test_data.glob(args.pattern))
    if not parquets:
        raise FileNotFoundError(f"No parquet files matched: {args.test_data / args.pattern}")

    context = RuntimeContext(args)
    summary_path = output_root / "video_gripper_detection_summary.tsv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for parquet_path in parquets:
            ep_args = episode_args(args, parquet_path, output_root)
            print(f"[{parquet_path.stem}] running gripper detection pipeline")
            try:
                result = run_pipeline(ep_args, context)
                record = summary_record(parquet_path.stem, "ok", result["payload"], result["output_json"])
            except Exception as exc:
                if args.stop_on_error:
                    raise
                print(f"[{parquet_path.stem}] skipped: {exc}")
                record = summary_record(parquet_path.stem, "skipped", error=str(exc))
            writer.writerow(common.json_ready(record))
            handle.flush()
    print(f"Wrote gripper detection summary: {summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect and track the robot gripper with SAM3 text prompt + VLM candidate selection.")
    parser.add_argument("--video", type=Path, default=DEFAULT_TEST_DATA / "episode_000000.mp4")
    parser.add_argument("--parquet", type=Path, default=DEFAULT_TEST_DATA / "episode_000000.parquet")
    parser.add_argument("--output-dir", type=Path, help="Defaults to video_gripper_detection_mapper/outputs/{vlm_model}.")
    parser.add_argument("--test-data", type=Path, default=DEFAULT_TEST_DATA)
    parser.add_argument("--pattern", default="episode_*.parquet")
    parser.add_argument("--single-episode", action="store_true")
    parser.add_argument("--stop-on-error", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--first-video-frame-index", type=int, default=0)
    parser.add_argument("--last-video-frame-index", type=int, default=-1)
    parser.add_argument("--device", default="auto")

    parser.add_argument("--text-prompt", default="robot gripper")
    parser.add_argument("--sam3-text-model", default=DEFAULT_SAM3_MODEL)
    parser.add_argument("--sam3-text-cache-dir", type=Path)
    parser.add_argument("--sam3-text-torch-dtype", choices=("auto", "fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument("--sam3-text-score-threshold", type=float, default=0.0)
    parser.add_argument("--sam3-text-mask-threshold", type=float, default=0.5)
    parser.add_argument("--max-candidates", type=int, default=10)
    parser.add_argument("--vlm-selector-max-candidates", type=int, default=5)
    parser.add_argument("--crop-padding", type=float, default=0.35)

    parser.add_argument("--vlm-model", default=os.environ.get("MODEL_NAME", "auto"))
    parser.add_argument("--vllm-base-url", default=os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"))
    parser.add_argument("--vllm-api-key", default=os.environ.get("VLLM_API_KEY", "EMPTY"))
    parser.add_argument("--vlm-max-new-tokens", type=int, default=512)
    parser.add_argument("--vlm-temperature", type=float, default=0.0)
    parser.add_argument("--vlm-top-p", type=float, default=0.95)
    parser.add_argument("--vlm-top-k", type=int, default=20)
    parser.add_argument("--vlm-min-p", type=float, default=0.0)
    parser.add_argument("--vlm-presence-penalty", type=float, default=1.5)
    parser.add_argument("--vlm-repetition-penalty", type=float, default=1.0)
    parser.add_argument("--vlm-timeout", type=int, default=300)
    parser.add_argument("--print-raw-response", action="store_true")

    parser.add_argument("--run-tracking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sam3-video-model", default=DEFAULT_SAM3_MODEL)
    parser.add_argument("--sam3-video-cache-dir", type=Path)
    parser.add_argument("--sam3-video-torch-dtype", choices=("auto", "fp32", "fp16", "bf16"), default="bf16")
    parser.add_argument("--sam3-video-binarize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sam3-video-obj-id", type=int, default=0)
    parser.add_argument("--sam3-video-prompt-type", choices=("mask", "bbox", "point"), default="mask")
    parser.add_argument("--tracking-reverse", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-tracking-masks", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-tracking-bbox-images", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-tracking-bbox-video", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--visualization-fps", type=float, default=10.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_batch(args)


if __name__ == "__main__":
    main()
