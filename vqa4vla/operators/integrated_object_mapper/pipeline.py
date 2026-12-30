#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urljoin


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from video_object_detection_mapper import common, run_sam3_text_candidates, sam3_tracking, vlm


DEFAULT_TEST_DATA = PROJECT_ROOT / "test_data_1000"
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "outputs"
DEFAULT_TASK_INSTRUCTION_COLUMN = "other_information.language_instruction_2"
DEFAULT_TASK_INSTRUCTION_FALLBACK_COLUMNS = [
    "other_information.language_instruction_2",
    "other_information.language_instruction_3",
    "annotation.instruction_add",
]
DEFAULT_SAM3_MODEL = os.environ.get("SAM3_MODEL", "facebook/sam3")
DEFAULT_DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


# TARGET_OBJECT_PROMPT = """
# Given instruction: {instruction}. Extract the short target object name and the specific referring expression in JSON format.
# """.strip()

TARGET_OBJECT_PROMPT = """
Given the instruction and the first frame of the video, identify the target object that the robot should directly manipulate.

Instruction: {instruction}

Return exactly this JSON schema:
{{
  "target_object": "target object name extracted from the instruction",
  "referring_expression": "specific phrase that can be used to point to the target object"
}}

The referring_expression must describe the same target object but may include useful visual or spatial attributes from the first frame.
""".strip()


POINTING_PROMPT = """
Point to the center of {target_object}. Report the object coordinate in JSON format.
""".strip()


TSV_FIELDS = [
    "episode_id",
    "status",
    "error",
    "instruction",
    "vlm_target_object",
    "vlm_point_xy",
    "best_candidate_index",
    "best_candidate_score",
    "best_candidate_bbox_xyxy",
    "best_candidate_center_xy",
    "best_candidate_distance_px",
    "num_candidates_total",
    "num_candidates_saved",
    "vlm_target_seconds",
    "vlm_pointing_seconds",
    "sam3_seconds",
    "select_seconds",
    "output_json",
]


class RuntimeContext:
    def __init__(self, args: argparse.Namespace):
        self.np, self.torch, self.imageio, self.Image, self.ImageDraw = common.load_common_modules()
        self.device = common.auto_device(self.torch, args.device)
        if self.device.startswith("cuda"):
            self.torch.backends.cuda.matmul.allow_tf32 = True
            self.torch.backends.cudnn.allow_tf32 = True
        if not args.skip_vlm:
            if args.vlm_backend == "vllm":
                args.vlm_model = resolve_vllm_model(args.vllm_base_url, args.vllm_api_key, args.vlm_model, args.vlm_timeout)
                self.vlm_client = vlm.build_vllm_json_client(args)
            else:
                self.vlm_client = build_dashscope_json_client(args)
        else:
            self.vlm_client = None
        self.sam3_model = None
        self.sam3_processor = None
        self.sam3_model_path = None
        self.sam3_video_model = None
        self.sam3_video_processor = None
        self.sam3_video_metadata = None
        if not args.skip_sam3:
            started = time.perf_counter()
            self.sam3_model, self.sam3_processor, self.sam3_model_path = run_sam3_text_candidates.load_sam3(
                args.sam3_model,
                args.sam3_cache_dir,
                self.torch,
                self.device,
                args.sam3_torch_dtype,
            )
            print(f"[timer] sam3_load: {time.perf_counter() - started:.3f}s", flush=True)
            print(f"Using SAM3 model: {self.sam3_model_path}", flush=True)

    def load_video_tracker(self, args):
        if self.sam3_video_model is None:
            self.sam3_video_model, self.sam3_video_processor, self.sam3_video_metadata = sam3_tracking.load_video_tracker(
                args, self.torch, self.device
            )
        return self.sam3_video_model, self.sam3_video_processor


def resolve_vllm_model(base_url: str, api_key: str, model: str, timeout: int) -> str:
    if model != "auto":
        return model
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/models",
        headers={"Authorization": f"Bearer {api_key}"},
        method="GET",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    for item in payload.get("data") or []:
        if isinstance(item, dict) and item.get("id"):
            resolved = str(item["id"])
            print(f"[vllm] using served model from /models: {resolved}", flush=True)
            return resolved
    raise RuntimeError(f"No served model found at {base_url.rstrip('/')}/models")


class DashScopeJSONClient:
    def __init__(
        self,
        model: str,
        base_url: str,
        chat_completions_url: str | None,
        api_key: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        timeout: int,
        enable_thinking: bool,
        print_raw_response: bool,
    ):
        if not api_key:
            raise RuntimeError("DashScope API key is missing. Set DASHSCOPE_API_KEY or pass --dashscope-api-key.")
        self.model = model
        self.url = chat_completions_url or urljoin(base_url.rstrip("/") + "/", "chat/completions")
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.timeout = timeout
        self.enable_thinking = enable_thinking
        self.print_raw_response = print_raw_response

    def chat_json(self, prompt: str, image_paths: list[Path]) -> tuple[dict[str, Any], str, str]:
        content = [common.text_part(prompt)]
        content.extend(common.image_part(image_path) for image_path in image_paths)
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": vlm.SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "enable_thinking": self.enable_thinking,
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            response_payload = json.loads(response.read().decode("utf-8"))
        if self.print_raw_response:
            print(json.dumps(response_payload, ensure_ascii=False, indent=2), flush=True)
        message = response_payload["choices"][0]["message"]
        raw_content = common.assistant_content(message)
        reasoning = common.assistant_reasoning(message)
        return common.parse_vlm_json(raw_content), raw_content, reasoning


def build_dashscope_json_client(args: argparse.Namespace) -> DashScopeJSONClient:
    return DashScopeJSONClient(
        model=args.dashscope_model,
        base_url=args.dashscope_base_url,
        chat_completions_url=args.dashscope_url,
        api_key=args.dashscope_api_key,
        max_tokens=args.vlm_max_new_tokens,
        temperature=args.vlm_temperature,
        top_p=args.vlm_top_p,
        timeout=args.vlm_timeout,
        enable_thinking=args.dashscope_enable_thinking,
        print_raw_response=args.print_raw_response,
    )


def safe_name(value: str) -> str:
    chars = []
    for char in str(value):
        chars.append(char if char.isalnum() or char in ("-", "_", ".") else "_")
    return "".join(chars).strip("_") or "value"


def print_timer(stage: str, seconds: float) -> None:
    print(f"[timer] {stage}: {seconds:.3f}s", flush=True)


def read_first_frame(context: RuntimeContext, video_path: Path, frame_index: int):
    frame = common.read_video_frame(context.imageio, video_path, frame_index)
    return context.Image.fromarray(frame).convert("RGB")


def save_first_frame(context: RuntimeContext, image, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=95)


def normalize_point(value: Any, width: int, height: int) -> list[float] | None:
    point = common.normalize_point(value, width, height)
    if point is None:
        return None
    return [float(point[0]), float(point[1])]


def normalize_point_1000(value: Any) -> list[float] | None:
    point = common.normalize_point(value, 1000, 1000)
    if point is None:
        return None
    return [float(point[0]), float(point[1])]


def point_1000_to_pixel(point: list[float], width: int, height: int) -> list[float]:
    return [float(point[0]) / 1000.0 * float(width), float(point[1]) / 1000.0 * float(height)]


def lowercase_first_char(text: str) -> str:
    return text[:1].lower() + text[1:] if text else text


def run_vlm_target_object(
    args: argparse.Namespace,
    context: RuntimeContext,
    instruction: str,
    first_frame_path: Path,
) -> dict[str, Any]:
    if args.skip_vlm:
        target_object = args.fake_label.strip()
        if not target_object:
            raise RuntimeError("--skip-vlm requires non-empty --fake-label")
        return {
            "target_object": target_object,
            "referring_expression": target_object,
            "prompt": None,
            "raw_response": {"target_object": target_object, "referring_expression": target_object},
            "raw_content": "",
            "reasoning": "",
        }
    if context.vlm_client is None:
        raise RuntimeError("VLM client was not initialized")
    prompt = TARGET_OBJECT_PROMPT.format(instruction=lowercase_first_char(instruction))
    #print(f"VLM target-object prompt:\n{prompt}", flush=True)
    parsed, raw_content, reasoning = context.vlm_client.chat_json(prompt, [first_frame_path])
    print(f"VLM target-object raw response:\n{raw_content}", flush=True)
    target_object = str(parsed.get("target_object") or parsed.get("object") or parsed.get("label") or "").strip()
    if not target_object:
        raise RuntimeError(f"VLM did not return target_object. Raw response: {raw_content}")
    referring_expression = str(parsed.get("referring_expression") or parsed.get("referring") or target_object).strip()
    if not referring_expression:
        referring_expression = target_object
    return {
        "backend": args.vlm_backend,
        "model": args.dashscope_model if args.vlm_backend == "dashscope" else args.vlm_model,
        "target_object": target_object,
        "referring_expression": referring_expression,
        "prompt": prompt,
        "raw_response": parsed,
        "raw_content": raw_content,
        "reasoning": reasoning,
    }


def run_vlm_pointing(
    args: argparse.Namespace,
    context: RuntimeContext,
    pointing_target: str,
    first_frame_path: Path,
    width: int,
    height: int,
) -> dict[str, Any]:
    if args.skip_vlm:
        point_1000 = normalize_point_1000(args.fake_point_xy)
        if point_1000 is None:
            raise RuntimeError("--skip-vlm requires --fake-point-xy x,y")
        point = point_1000_to_pixel(point_1000, width, height)
        return {
            "pointing_target": pointing_target,
            "point_1000": point_1000,
            "point_xy": point,
            "prompt": None,
            "raw_response": {"pointing_target": pointing_target, "point_2d": point_1000},
            "raw_content": "",
            "reasoning": "",
        }
    if context.vlm_client is None:
        raise RuntimeError("VLM client was not initialized")
    prompt = POINTING_PROMPT.format(target_object=pointing_target, width=width, height=height)
    print(f"VLM pointing prompt:\n{prompt}", flush=True)
    parsed, raw_content, reasoning = context.vlm_client.chat_json(prompt, [first_frame_path])
    print(f"VLM raw response:\n{raw_content}", flush=True)
    point_1000 = normalize_point_1000(parsed.get("point_2d") or parsed.get("point_xy") or parsed.get("point"))
    if point_1000 is None:
        raise RuntimeError(f"VLM did not return a valid point_xy. Raw response: {raw_content}")
    point = point_1000_to_pixel(point_1000, width, height)
    return {
        "backend": args.vlm_backend,
        "model": args.dashscope_model if args.vlm_backend == "dashscope" else args.vlm_model,
        "pointing_target": pointing_target,
        "point_1000": point_1000,
        "point_xy": point,
        "prompt": prompt,
        "raw_response": parsed,
        "raw_content": raw_content,
        "reasoning": reasoning,
    }


def bbox_center(bbox: list[float] | None) -> list[float] | None:
    if bbox is None:
        return None
    return [(float(bbox[0]) + float(bbox[2])) / 2.0, (float(bbox[1]) + float(bbox[3])) / 2.0]


def distance(a: list[float] | None, b: list[float] | None) -> float | None:
    if a is None or b is None:
        return None
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def run_sam3_candidates(
    args: argparse.Namespace,
    context: RuntimeContext,
    image,
    label: str,
    output_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], float]:
    if args.skip_sam3:
        return [], {"skipped": True}, 0.0
    if context.sam3_model is None or context.sam3_processor is None:
        raise RuntimeError("SAM3 model was not initialized")
    started = time.perf_counter()
    processed, metadata = run_sam3_text_candidates.run_sam3_text(
        context.np,
        context.torch,
        context.sam3_model,
        context.sam3_processor,
        image,
        label,
        context.device,
        args.score_threshold,
        args.mask_threshold,
    )
    sam3_seconds = time.perf_counter() - started
    candidates = run_sam3_text_candidates.processed_to_candidates(context.np, context.torch, processed)
    save_args = argparse.Namespace(max_candidates=args.max_candidates, crop_padding=args.crop_padding)
    detections = run_sam3_text_candidates.save_candidates(
        save_args,
        context.Image,
        context.ImageDraw,
        context.np,
        image,
        candidates,
        output_dir,
    )
    return detections, {"prompt_metadata": metadata, "num_candidates_total": len(candidates)}, sam3_seconds


def score_value(detection: dict[str, Any]) -> float:
    score = detection.get("score")
    if score is None:
        return float("-inf")
    try:
        return float(score)
    except (TypeError, ValueError):
        return float("-inf")


def choose_best_candidate(
    detections: list[dict[str, Any]],
    point_xy: list[float],
    distance_topk: int,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    candidates = []
    for detection in detections:
        center = bbox_center(detection.get("bbox_from_mask") or detection.get("bbox_from_model"))
        dist = distance(center, point_xy)
        detection["center_xy"] = center
        detection["distance_to_vlm_point_px"] = dist
        if dist is None:
            continue
        candidates.append(detection)
    candidates = sorted(candidates, key=lambda item: float(item["distance_to_vlm_point_px"]))
    topk = candidates[: max(1, int(distance_topk))]
    best = max(topk, key=score_value) if topk else None
    return best, topk


def save_pointing_overlay(
    context: RuntimeContext,
    image,
    target_object: str,
    point_xy: list[float],
    output_path: Path,
) -> str:
    overlay = image.copy()
    draw = context.ImageDraw.Draw(overlay)
    x, y = point_xy
    radius = max(8, round(min(image.size) * 0.018))
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill="yellow", outline="black", width=3)
    draw.line((x - radius * 2, y, x + radius * 2, y), fill="black", width=2)
    draw.line((x, y - radius * 2, x, y + radius * 2), fill="black", width=2)
    draw.text((max(0, x + radius + 4), max(0, y - radius - 2)), target_object, fill="yellow")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(output_path, quality=95)
    return str(output_path)


def save_best_overlay(context: RuntimeContext, image, best: dict[str, Any] | None, point_xy: list[float], output_path: Path) -> str | None:
    if best is None:
        return None
    bbox = best.get("bbox_from_mask") or best.get("bbox_from_model")
    overlay = image.copy()
    draw = context.ImageDraw.Draw(overlay)
    if bbox is not None:
        draw.rectangle(tuple(bbox), outline="red", width=4)
    x, y = point_xy
    radius = 8
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill="yellow", outline="black", width=2)
    center = best.get("center_xy")
    if center is not None:
        cx, cy = center
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), outline="cyan", width=4)
        draw.line((x, y, cx, cy), fill="cyan", width=3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(output_path, quality=95)
    return str(output_path)


def get_task_instruction_with_fallback(parquet_path: Path, columns: list[str]) -> tuple[str, str]:
    rows = common.load_rows(parquet_path)
    if not rows:
        raise RuntimeError(f"Empty parquet: {parquet_path}")
    row = rows[0]
    checked = []
    for column in columns:
        checked.append(column)
        text = common.parse_text(row.get(column))
        if text:
            return text, column
    raise KeyError(f"Task instruction columns are missing or empty: {checked}")


def run_target_tracking(args, context: RuntimeContext, payload: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    best = ((payload.get("selection") or {}).get("best_candidate") or {})
    mask_path = best.get("mask_path")
    if not mask_path:
        raise RuntimeError("Selected target candidate has no mask_path")
    mask = context.np.asarray(context.Image.open(mask_path).convert("L")) > 0
    model, processor = context.load_video_tracker(args)
    frames, metadata = sam3_tracking.track_video(
        context.np, context.torch, model, processor, Path(payload["video_path"]),
        best.get("bbox_from_mask") or best.get("bbox_from_model"), mask,
        payload["vlm_pointing"]["point_xy"], payload["image_size"][0], payload["image_size"][1],
        0, context.device, args.sam3_video_torch_dtype, True, "mask", payload["first_video_frame_index"], False,
    )
    for frame in frames:
        frame.pop("mask", None)
    tracking = {"model": context.sam3_video_metadata, "num_frames": len(frames), "frames": frames, "tracking_metadata": metadata}
    path = output_dir / "video_object_tracking.json"
    path.write_text(json.dumps(common.json_ready(tracking), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"num_frames": len(frames), "output_json": str(path), "metadata": metadata}


def run_episode(args: argparse.Namespace, context: RuntimeContext, parquet_path: Path) -> dict[str, Any]:
    episode_id = parquet_path.stem
    video_path = parquet_path.with_suffix(".mp4")
    output_dir = args.output_root / episode_id
    output_dir.mkdir(parents=True, exist_ok=True)
    started_total = time.perf_counter()

    instruction, instruction_column = get_task_instruction_with_fallback(parquet_path, args.task_instruction_columns)
    first_frame = read_first_frame(context, video_path, args.first_video_frame_index)
    width, height = first_frame.size
    first_frame_path = output_dir / "first_frame.jpg"
    save_first_frame(context, first_frame, first_frame_path)

    started = time.perf_counter()
    vlm_target_object = run_vlm_target_object(args, context, instruction, first_frame_path)
    vlm_target_seconds = time.perf_counter() - started
    print_timer(f"{episode_id}.vlm_target_object", vlm_target_seconds)

    target_object = vlm_target_object["target_object"]
    pointing_target = vlm_target_object.get("referring_expression") or target_object
    sam3_text_prompt = target_object if args.sam3_prompt_source == "target_object" else pointing_target
    started = time.perf_counter()
    vlm_pointing = run_vlm_pointing(args, context, pointing_target, first_frame_path, width, height)
    vlm_pointing_seconds = time.perf_counter() - started
    vlm_pointing["pointing_overlay_path"] = save_pointing_overlay(
        context,
        first_frame,
        pointing_target,
        vlm_pointing["point_xy"],
        output_dir / "pointing_overlay.jpg",
    )
    print_timer(f"{episode_id}.vlm_pointing", vlm_pointing_seconds)

    sam3_output_dir = output_dir / "sam3_candidates"
    detections, sam3_metadata, sam3_seconds = run_sam3_candidates(
        args,
        context,
        first_frame,
        sam3_text_prompt,
        sam3_output_dir,
    )
    print_timer(f"{episode_id}.sam3_text", sam3_seconds)

    started = time.perf_counter()
    best, distance_top_candidates = choose_best_candidate(detections, vlm_pointing["point_xy"], args.distance_topk)
    select_seconds = time.perf_counter() - started
    best_overlay = save_best_overlay(context, first_frame, best, vlm_pointing["point_xy"], output_dir / "best_candidate_overlay.jpg")

    payload = {
        "status": "ok",
        "episode_id": episode_id,
        "video_path": str(video_path),
        "parquet_path": str(parquet_path),
        "first_video_frame_index": args.first_video_frame_index,
        "first_frame_path": str(first_frame_path),
        "image_size": [width, height],
        "instruction": instruction,
        "instruction_column": instruction_column,
        "instruction_fallback_columns": args.task_instruction_columns,
        "vlm_target_object": vlm_target_object,
        "vlm_pointing": vlm_pointing,
        "sam3": {
            "model": args.sam3_model,
            "model_path": str(context.sam3_model_path) if context.sam3_model_path is not None else None,
            "device": context.device,
            "score_threshold": args.score_threshold,
            "mask_threshold": args.mask_threshold,
            "max_candidates": args.max_candidates,
            "text_prompt": sam3_text_prompt,
            "prompt_source": args.sam3_prompt_source,
            **sam3_metadata,
            "detections": detections,
        },
        "selection": {
            "method": "distance_topk_then_highest_sam3_score",
            "distance_topk": args.distance_topk,
            "distance_top_candidates": distance_top_candidates,
            "best_candidate": best,
            "best_overlay_path": best_overlay,
        },
        "timing_seconds": {
            "vlm_target_object": vlm_target_seconds,
            "vlm_pointing": vlm_pointing_seconds,
            "sam3_text": sam3_seconds,
            "select_best": select_seconds,
            "total": time.perf_counter() - started_total,
        },
    }
    if args.run_tracking:
        started = time.perf_counter()
        payload["tracking"] = run_target_tracking(args, context, payload, output_dir)
        payload["timing_seconds"]["tracking"] = time.perf_counter() - started
    output_json = output_dir / "video_object_detection_new.json"
    output_json.write_text(json.dumps(common.json_ready(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    payload["output_json"] = str(output_json)
    return payload


def tsv_record(record: dict[str, Any]) -> dict[str, Any]:
    if record.get("status") != "ok":
        row = {field: "" for field in TSV_FIELDS}
        row.update({"episode_id": record.get("episode_id", ""), "status": record.get("status", "error"), "error": record.get("error", "")})
        return row
    vlm_target_object = record.get("vlm_target_object") or {}
    vlm_pointing = record.get("vlm_pointing") or {}
    sam3 = record.get("sam3") or {}
    best = ((record.get("selection") or {}).get("best_candidate") or {})
    timing = record.get("timing_seconds") or {}
    row = {
        "episode_id": record.get("episode_id", ""),
        "status": "ok",
        "error": "",
        "instruction": record.get("instruction", ""),
        "vlm_target_object": vlm_target_object.get("target_object"),
        "vlm_point_xy": vlm_pointing.get("point_xy"),
        "best_candidate_index": best.get("index"),
        "best_candidate_score": best.get("score"),
        "best_candidate_bbox_xyxy": best.get("bbox_from_mask") or best.get("bbox_from_model"),
        "best_candidate_center_xy": best.get("center_xy"),
        "best_candidate_distance_px": best.get("distance_to_vlm_point_px"),
        "num_candidates_total": sam3.get("num_candidates_total"),
        "num_candidates_saved": len(sam3.get("detections") or []),
        "vlm_target_seconds": timing.get("vlm_target_object"),
        "vlm_pointing_seconds": timing.get("vlm_pointing"),
        "sam3_seconds": timing.get("sam3_text"),
        "select_seconds": timing.get("select_best"),
        "output_json": record.get("output_json", ""),
    }
    for key, value in list(row.items()):
        if isinstance(value, (list, dict)):
            row[key] = json.dumps(value, ensure_ascii=False)
    return row


def iter_parquets(args: argparse.Namespace) -> list[Path]:
    parquets = sorted(args.test_data.glob(args.pattern))
    if args.limit is not None:
        parquets = parquets[: args.limit]
    if args.episode_id:
        wanted = set(args.episode_id)
        parquets = [path for path in parquets if path.stem in wanted]
    if not parquets:
        raise FileNotFoundError(f"No parquet files matched {args.test_data / args.pattern}")
    return parquets


def run_batch(args: argparse.Namespace) -> None:
    args.output_root.mkdir(parents=True, exist_ok=True)
    context = RuntimeContext(args)
    records = []
    summary_jsonl = args.output_root / "summary.jsonl"
    with summary_jsonl.open("w", encoding="utf-8") as jsonl:
        for parquet_path in iter_parquets(args):
            record: dict[str, Any] = {"episode_id": parquet_path.stem, "parquet_path": str(parquet_path)}
            try:
                print(f"[{parquet_path.stem}] running VLM pointing -> SAM3 text candidates -> nearest-center selection", flush=True)
                record = run_episode(args, context, parquet_path)
                print(
                    f"[{parquet_path.stem}] target={record['vlm_target_object']['target_object']!r} "
                    f"point={record['vlm_pointing']['point_xy']} "
                    f"best={((record.get('selection') or {}).get('best_candidate') or {}).get('index')}",
                    flush=True,
                )
            except Exception as exc:
                if args.stop_on_error:
                    raise
                record.update({"status": "error", "error": str(exc)})
                print(f"[{parquet_path.stem}] error: {exc}", flush=True)
            records.append(record)
            jsonl.write(json.dumps(common.json_ready(record), ensure_ascii=False) + "\n")
            jsonl.flush()

    summary_tsv = args.output_root / "summary.tsv"
    with summary_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TSV_FIELDS, delimiter="\t")
        writer.writeheader()
        for record in records:
            writer.writerow(tsv_record(record))
    print(f"Wrote summary JSONL: {summary_jsonl}")
    print(f"Wrote summary TSV: {summary_tsv}")


def parse_point_arg(value: str | None) -> list[float] | None:
    if value is None:
        return None
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("point must be x,y")
    return [float(parts[0]), float(parts[1])]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VLM pointing + SAM3 top-10 candidate mapper for first video frames.")
    parser.add_argument("--test-data", type=Path, default=DEFAULT_TEST_DATA)
    parser.add_argument("--pattern", default="episode_*.parquet")
    parser.add_argument("--episode-id", action="append", help="Restrict to one episode id. Can be repeated.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--stop-on-error", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--task-instruction-column",
        dest="task_instruction_columns",
        action="append",
        default=None,
        help="Task instruction column fallback order. Can be repeated.",
    )
    parser.add_argument("--first-video-frame-index", type=int, default=0)
    parser.add_argument("--run-tracking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--sam3-video-model", default=DEFAULT_SAM3_MODEL)
    parser.add_argument("--sam3-video-cache-dir", type=Path, default=None)
    parser.add_argument("--sam3-video-torch-dtype", choices=("auto", "fp32", "fp16", "bf16"), default="bf16")

    parser.add_argument("--vlm-backend", choices=("vllm", "dashscope"), default=os.environ.get("VLM_BACKEND", "vllm"))
    parser.add_argument("--vlm-model", default=os.environ.get("MODEL_NAME", "auto"), help="Model served by the local vLLM backend.")
    parser.add_argument("--vllm-base-url", default=os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"))
    parser.add_argument("--vllm-api-key", default=os.environ.get("VLLM_API_KEY", "EMPTY"))
    parser.add_argument("--dashscope-base-url", default=os.environ.get("DASHSCOPE_BASE_URL", DEFAULT_DASHSCOPE_BASE_URL))
    parser.add_argument("--dashscope-url", default=os.environ.get("DASHSCOPE_CHAT_COMPLETIONS_URL"))
    parser.add_argument("--dashscope-api-key", default=os.environ.get("DASHSCOPE_API_KEY", ""))
    parser.add_argument("--dashscope-model", default=os.environ.get("DASHSCOPE_MODEL", ""))
    parser.add_argument("--dashscope-enable-thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--vlm-max-new-tokens", type=int, default=256)
    parser.add_argument("--vlm-temperature", type=float, default=0.0)
    parser.add_argument("--vlm-top-p", type=float, default=0.95)
    parser.add_argument("--vlm-top-k", type=int, default=20)
    parser.add_argument("--vlm-min-p", type=float, default=0.0)
    parser.add_argument("--vlm-presence-penalty", type=float, default=1.5)
    parser.add_argument("--vlm-repetition-penalty", type=float, default=1.0)
    parser.add_argument("--vlm-timeout", type=int, default=300)
    parser.add_argument("--print-raw-response", action="store_true")

    parser.add_argument("--sam3-model", default=DEFAULT_SAM3_MODEL)
    parser.add_argument("--sam3-cache-dir", type=Path, default=None)
    parser.add_argument("--sam3-torch-dtype", choices=("auto", "fp32", "fp16", "bf16"), default="bf16")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--sam3-prompt-source",
        choices=("referring_expression", "target_object"),
        default="referring_expression",
        help="Text sent to SAM3. VLM pointing always continues to use the referring expression.",
    )
    parser.add_argument("--score-threshold", type=float, default=0.0)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--max-candidates", type=int, default=10)
    parser.add_argument("--distance-topk", type=int, default=3, help="Choose this many nearest-center candidates, then select the highest SAM3 score.")
    parser.add_argument("--crop-padding", type=float, default=0.35)

    parser.add_argument("--skip-vlm", action="store_true", help="Smoke-test path without calling vLLM.")
    parser.add_argument("--fake-label", default="object", help="Label used with --skip-vlm.")
    parser.add_argument("--fake-point-xy", type=parse_point_arg, default=None, help="Pixel point x,y used with --skip-vlm.")
    parser.add_argument("--skip-sam3", action="store_true", help="Smoke-test path without loading/running SAM3.")
    args = parser.parse_args()
    if args.task_instruction_columns is None:
        args.task_instruction_columns = list(DEFAULT_TASK_INSTRUCTION_FALLBACK_COLUMNS)
    return args


def main() -> None:
    run_batch(parse_args())


if __name__ == "__main__":
    main()
