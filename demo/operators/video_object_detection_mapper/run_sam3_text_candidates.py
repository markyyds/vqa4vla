#!/usr/bin/env python3
from __future__ import annotations

import argparse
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

from video_object_detection_mapper import common


DEFAULT_INPUT_ROOT = SCRIPT_DIR / "outputs" / "auto"
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "outputs" / "sam3_text_candidates"
DEFAULT_SAM3_MODEL = os.environ.get("SAM3_MODEL", "facebook/sam3")


def auto_device(torch, requested: str) -> str:
    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_modelscope_model(model_name: str, cache_dir: Path | None) -> Path:
    model_path = Path(model_name)
    if model_path.exists():
        return model_path
    if cache_dir is not None:
        cached_model_path = cache_dir / model_name
        if cached_model_path.exists():
            return cached_model_path
    return common.snapshot_download_model(model_name, cache_dir)


def load_sam3(model_name: str, cache_dir: Path | None, torch, device: str, dtype_name: str):
    from transformers import Sam3Model, Sam3Processor

    model_path = resolve_modelscope_model(model_name, cache_dir)
    dtype = common.torch_dtype(torch, dtype_name)
    model_kwargs: dict[str, Any] = {"local_files_only": True}
    if dtype is not None:
        model_kwargs["torch_dtype"] = dtype
    model = Sam3Model.from_pretrained(model_path, **model_kwargs)
    model.to(device)
    model.eval()
    processor = Sam3Processor.from_pretrained(model_path, local_files_only=True)
    return model, processor, model_path


def load_vlm_payload(episode_dir: Path) -> dict[str, Any]:
    path = episode_dir / "vlm_stage.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing VLM stage JSON: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    target_payload = payload.get("vlm_target")
    if not isinstance(target_payload, dict):
        raise RuntimeError(f"Invalid VLM payload in {path}: missing vlm_target")
    return payload


def prompt_from_vlm(vlm_payload: dict[str, Any], prompt_field: str, override_prompt: str | None = None) -> str:
    if override_prompt is not None and override_prompt.strip():
        return override_prompt.strip()
    target_payload = vlm_payload["vlm_target"]
    prompt = str(target_payload.get(prompt_field) or "").strip()
    if not prompt:
        raise RuntimeError(f"VLM target field is empty: {prompt_field}")
    return prompt


def first_frame_path(episode_dir: Path, vlm_payload: dict[str, Any]) -> Path:
    local = episode_dir / "first_frame.jpg"
    if local.exists():
        return local
    frame_context = vlm_payload.get("frame_context") or {}
    path = Path(frame_context.get("first_frame_path") or "")
    if path.exists():
        return path
    raise FileNotFoundError(f"Missing first frame for {episode_dir}")


def run_sam3_text(np, torch, model, processor, image, prompt: str, device: str, score_threshold: float, mask_threshold: float):
    inputs = processor(images=image, text=prompt, return_tensors="pt")
    inputs = common.move_inputs_to_device(dict(inputs), device)
    with torch.inference_mode():
        outputs = model(**inputs)
    target_sizes = [(image.height, image.width)]
    processed = processor.post_process_instance_segmentation(
        outputs,
        threshold=score_threshold,
        mask_threshold=mask_threshold,
        target_sizes=target_sizes,
    )[0]
    metadata = {
        "prompt": prompt,
        "target_sizes": [list(target_sizes[0])],
        "input_keys": sorted(inputs.keys()),
        "output_fields": sorted(name for name in dir(outputs) if not name.startswith("_")),
        "processed_keys": sorted(processed.keys()),
    }
    return processed, metadata


def processed_to_candidates(np, torch, processed: dict[str, Any]) -> list[dict[str, Any]]:
    masks_value = processed.get("masks")
    if masks_value is not None:
        masks_np = common.tensor_to_numpy(np, torch, masks_value)
        masks_np = np.asarray(masks_np).squeeze()
        if masks_np.ndim == 2:
            masks_np = masks_np[None, ...]
        elif masks_np.ndim > 3:
            masks_np = masks_np.reshape((-1,) + masks_np.shape[-2:])
        boxes = common.tensor_to_numpy(np, torch, processed.get("boxes"))
        scores = common.tensor_to_numpy(np, torch, processed.get("scores"))
        candidates = []
        for idx in range(len(masks_np)):
            candidate: dict[str, Any] = {"mask": masks_np[idx]}
            if boxes is not None and idx < len(boxes):
                candidate["box"] = [float(value) for value in boxes[idx].tolist()]
            if scores is not None and idx < len(scores):
                candidate["score"] = float(scores[idx])
            candidates.append(candidate)
        return candidates

    segmentation = processed.get("segmentation")
    segments_info = processed.get("segments_info") or []
    if segmentation is None:
        return []
    segmentation_np = common.tensor_to_numpy(np, torch, segmentation)
    candidates = []
    for idx, info in enumerate(segments_info):
        segment_id = info.get("id", idx)
        mask = segmentation_np == segment_id
        if not mask.any():
            continue
        normalized_info = common.json_ready(info)
        candidates.append({"mask": mask, "score": score_from_segment(normalized_info), "segment_info": normalized_info})
    return candidates


def score_from_segment(info: dict[str, Any]) -> float | None:
    for key in ("score", "confidence", "predicted_iou"):
        if key in info and info[key] is not None:
            return float(info[key])
    return None


def save_candidates(args, Image, ImageDraw, np, image, candidates: list[dict[str, Any]], output_dir: Path):
    candidate_dir = output_dir / "sam3_text_candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    scored_masks = [
        (idx, candidate)
        for idx, candidate in enumerate(candidates)
    ]
    scored_masks = sorted(
        scored_masks,
        key=lambda item: item[1].get("score") if item[1].get("score") is not None else float("-inf"),
        reverse=True,
    )
    detections = []
    for rank_idx, (source_idx, candidate) in enumerate(scored_masks[: args.max_candidates]):
        mask = candidate["mask"]
        bbox = common.mask_to_bbox(np, mask)
        model_box = candidate.get("box")
        mask_path = candidate_dir / f"candidate_mask_{rank_idx:02d}.png"
        overlay_path = candidate_dir / f"candidate_overlay_{rank_idx:02d}.jpg"
        context_bbox_path = candidate_dir / f"candidate_context_bbox_{rank_idx:02d}.jpg"
        common.save_mask_png(Image, np, mask, mask_path)
        common.save_overlay(Image, ImageDraw, np, image, mask, None, bbox, overlay_path)
        saved_context_path = common.save_bbox_context_crop(
            ImageDraw,
            image,
            bbox,
            context_bbox_path,
            crop_padding=args.crop_padding,
        )
        detections.append(
            {
                "index": rank_idx,
                "source_index": source_idx,
                "score": candidate.get("score"),
                "bbox_from_mask": bbox,
                "bbox_from_model": model_box,
                "segment_info": candidate.get("segment_info"),
                "mask_path": str(mask_path),
                "overlay_path": str(overlay_path),
                "context_bbox_path": saved_context_path,
            }
        )
    return detections


def run_episode(args, np, torch, Image, ImageDraw, model, processor, episode_dir: Path, device: str) -> dict[str, Any]:
    vlm_payload = load_vlm_payload(episode_dir)
    prompt = prompt_from_vlm(vlm_payload, args.prompt_field, args.text_prompt)
    frame_path = first_frame_path(episode_dir, vlm_payload)
    image = Image.open(frame_path).convert("RGB")
    output_dir = args.output_root / episode_dir.name
    output_dir.mkdir(parents=True, exist_ok=True)
    first_frame_out = output_dir / "first_frame.jpg"
    if not first_frame_out.exists():
        image.save(first_frame_out)

    started = time.perf_counter()
    processed, metadata = run_sam3_text(
        np,
        torch,
        model,
        processor,
        image,
        prompt,
        device,
        args.score_threshold,
        args.mask_threshold,
    )
    seconds = time.perf_counter() - started
    candidates = processed_to_candidates(np, torch, processed)
    detections = save_candidates(args, Image, ImageDraw, np, image, candidates, output_dir)
    payload = {
        "status": "ok",
        "episode_id": episode_dir.name,
        "input_episode_dir": str(episode_dir),
        "first_frame_path": str(frame_path),
        "vlm_stage_json": str(episode_dir / "vlm_stage.json"),
        "prompt_field": args.prompt_field,
        "text_prompt_override": args.text_prompt,
        "text_prompt": prompt,
        "vlm_target": vlm_payload.get("vlm_target"),
        "sam3_model": args.sam3_model,
        "sam3_model_path": str(args.sam3_model_path),
        "device": device,
        "score_threshold": args.score_threshold,
        "mask_threshold": args.mask_threshold,
        "num_masks_total": len(candidates),
        "num_masks_saved": len(detections),
        "prompt_metadata": metadata,
        "detections": detections,
        "timing_seconds": {"sam3_text_seconds": seconds},
    }
    output_json = output_dir / "sam3_text_candidates.json"
    output_json.write_text(json.dumps(common.json_ready(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def episode_dirs(root: Path, pattern: str) -> list[Path]:
    dirs = sorted(path for path in root.glob(pattern) if path.is_dir())
    if not dirs:
        raise FileNotFoundError(f"No episode directories matched: {root / pattern}")
    return dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate SAM3 text-prompt candidate masks from VLM target objects.")
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--pattern", default="episode_*")
    parser.add_argument("--sam3-model", default=DEFAULT_SAM3_MODEL)
    parser.add_argument("--sam3-cache-dir", type=Path, default=None)
    parser.add_argument("--sam3-torch-dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--prompt-field", choices=["target_object", "referring_expression"], default="target_object")
    parser.add_argument("--text-prompt", help="Override the VLM target text with an explicit SAM3 text prompt.")
    parser.add_argument("--score-threshold", type=float, default=0.0)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--max-candidates", type=int, default=10)
    parser.add_argument("--crop-padding", type=float, default=0.35)
    parser.add_argument("--stop-on-error", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np, torch, _imageio, Image, ImageDraw = common.load_common_modules()
    device = auto_device(torch, args.device)
    started = time.perf_counter()
    model, processor, model_path = load_sam3(args.sam3_model, args.sam3_cache_dir, torch, device, args.sam3_torch_dtype)
    args.sam3_model_path = model_path
    print(f"[timer] sam3_load: {time.perf_counter() - started:.3f}s")
    print(f"Using SAM3 model: {model_path}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    summary = []
    for episode_dir in episode_dirs(args.input_root, args.pattern):
        try:
            payload = run_episode(args, np, torch, Image, ImageDraw, model, processor, episode_dir, device)
            summary.append(
                {
                    "episode_id": episode_dir.name,
                    "status": "ok",
                    "text_prompt": payload["text_prompt"],
                    "num_masks_saved": payload["num_masks_saved"],
                    "sam3_text_seconds": payload["timing_seconds"]["sam3_text_seconds"],
                    "output_json": str(args.output_root / episode_dir.name / "sam3_text_candidates.json"),
                }
            )
            print(f"[{episode_dir.name}] prompt={payload['text_prompt']!r} saved {payload['num_masks_saved']} SAM3 text candidates")
        except Exception as exc:
            if args.stop_on_error:
                raise
            summary.append({"episode_id": episode_dir.name, "status": "error", "error": str(exc)})
            print(f"[{episode_dir.name}] skipped: {exc}")
    summary_path = args.output_root / "sam3_text_candidates_summary.json"
    summary_path.write_text(json.dumps(common.json_ready(summary), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote SAM3 text candidate summary: {summary_path}")


if __name__ == "__main__":
    main()
