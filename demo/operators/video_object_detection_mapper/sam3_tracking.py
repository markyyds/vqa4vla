from __future__ import annotations

from pathlib import Path
from typing import Any
import time

from video_object_detection_mapper import common


def print_timer(stage: str, seconds: float) -> None:
    print(f"[timer] sam3_tracking.{stage}: {seconds:.3f}s", flush=True)


def load_video_tracker(args, torch, device: str):
    try:
        from transformers import Sam3TrackerVideoModel, Sam3TrackerVideoProcessor
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency 'transformers' with Sam3TrackerVideoModel/Sam3TrackerVideoProcessor. "
            "Install a SAM3-video-capable Transformers build in the main .venv."
        ) from exc

    requested_model_path = Path(args.sam3_video_model)
    if requested_model_path.exists():
        model_dir = requested_model_path
    elif args.sam3_video_cache_dir is not None and (args.sam3_video_cache_dir / args.sam3_video_model).exists():
        model_dir = args.sam3_video_cache_dir / args.sam3_video_model
    else:
        model_dir = common.snapshot_download_model(args.sam3_video_model, args.sam3_video_cache_dir)
    dtype = common.torch_dtype(torch, args.sam3_video_torch_dtype)
    model_kwargs: dict[str, Any] = {"local_files_only": True}
    if dtype is not None:
        model_kwargs["torch_dtype"] = dtype
    model = Sam3TrackerVideoModel.from_pretrained(str(model_dir), **model_kwargs)
    if dtype is not None:
        model = model.to(device, dtype=dtype)
    else:
        model = model.to(device)
    model.eval()
    processor = Sam3TrackerVideoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    return model, processor, {
        "model": args.sam3_video_model,
        "model_dir": str(model_dir),
        "torch_dtype": args.sam3_video_torch_dtype,
        "device": device,
        "loader": "transformers.Sam3TrackerVideoModel",
    }


def point_from_bbox_or_point(bbox: list[float] | None, point_xy: list[float]) -> list[float]:
    if bbox is not None:
        return [(float(bbox[0]) + float(bbox[2])) / 2.0, (float(bbox[1]) + float(bbox[3])) / 2.0]
    return [float(point_xy[0]), float(point_xy[1])]


def add_prompt_to_session(
    processor,
    inference_session,
    bbox: list[float] | None,
    mask: Any | None,
    point_xy: list[float],
    obj_id: int,
    prompt_type: str,
    frame_idx: int = 0,
) -> tuple[str, list[float] | None]:
    prompt_point = point_from_bbox_or_point(bbox, point_xy)
    if prompt_type == "mask" and mask is not None:
        processor.add_inputs_to_inference_session(
            inference_session=inference_session,
            frame_idx=int(frame_idx),
            obj_ids=int(obj_id),
            input_masks=mask,
        )
        return "mask_from_selected_candidate", prompt_point
    if prompt_type == "bbox" and bbox is not None:
        processor.add_inputs_to_inference_session(
            inference_session=inference_session,
            frame_idx=int(frame_idx),
            obj_ids=int(obj_id),
            input_boxes=[[[float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])]]],
        )
        return "bbox_from_selected_candidate", prompt_point
    processor.add_inputs_to_inference_session(
        inference_session=inference_session,
        frame_idx=int(frame_idx),
        obj_ids=int(obj_id),
        input_points=[[[[float(prompt_point[0]), float(prompt_point[1])]]]],
        input_labels=[[[1]]],
    )
    return "point_from_selected_bbox" if bbox is not None else "molmopoint", prompt_point


def first_mask_from_postprocessed(np, torch, masks: Any):
    masks = common.tensor_to_numpy(np, torch, masks).squeeze()
    if masks.ndim == 2:
        return masks
    if masks.ndim >= 3:
        return masks.reshape((-1,) + masks.shape[-2:])[0]
    return None


def postprocess_output_mask(np, torch, processor, inference_session, output, binarize: bool):
    processed = processor.post_process_masks(
        [output.pred_masks],
        original_sizes=[[inference_session.video_height, inference_session.video_width]],
        binarize=binarize,
    )[0]
    return first_mask_from_postprocessed(np, torch, processed)


def track_video(
    np,
    torch,
    model,
    processor,
    video_path: Path,
    bbox: list[float] | None,
    mask: Any | None,
    point_xy: list[float],
    frame_width: int,
    frame_height: int,
    obj_id: int,
    device: str,
    dtype_name: str,
    binarize: bool,
    prompt_type: str,
    prompt_frame_idx: int = 0,
    reverse: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import transformers

    dtype = common.torch_dtype(torch, dtype_name)
    started = time.perf_counter()
    video_frames, _metadata = transformers.video_utils.load_video(str(video_path))
    print_timer("load_video", time.perf_counter() - started)
    started = time.perf_counter()
    inference_session = processor.init_video_session(
        video=video_frames,
        inference_device=device,
        dtype=dtype,
    )
    print_timer("init_video_session", time.perf_counter() - started)

    started = time.perf_counter()
    tracking_prompt_type, prompt_point = add_prompt_to_session(
        processor,
        inference_session,
        bbox,
        mask,
        point_xy,
        obj_id,
        prompt_type,
        frame_idx=prompt_frame_idx,
    )
    print_timer("add_prompt", time.perf_counter() - started)

    frame_records: list[dict[str, Any]] = []
    autocast_context = torch.autocast("cuda", dtype=dtype) if device.startswith("cuda") and dtype is not None else common.null_context()
    seen: set[int] = set()
    initial_inference_seconds = 0.0
    initial_postprocess_seconds = 0.0
    propagate_next_seconds = 0.0
    propagate_postprocess_seconds = 0.0
    propagate_bbox_seconds = 0.0
    propagated_outputs = 0
    saved_output_frames = 0
    with torch.inference_mode(), autocast_context:
        started = time.perf_counter()
        initial_output = model(inference_session=inference_session, frame_idx=int(prompt_frame_idx))
        initial_inference_seconds = time.perf_counter() - started
        started = time.perf_counter()
        initial_mask = postprocess_output_mask(np, torch, processor, inference_session, initial_output, binarize)
        initial_postprocess_seconds = time.perf_counter() - started
        if initial_mask is not None:
            started = time.perf_counter()
            bbox = common.mask_to_bbox(np, initial_mask)
            propagate_bbox_seconds += time.perf_counter() - started
            frame_records.append(
                {
                    "frame_index": int(prompt_frame_idx),
                    "mask": initial_mask,
                    "bbox_xyxy": bbox,
                }
            )
            seen.add(int(prompt_frame_idx))
            saved_output_frames += 1

        iterator = model.propagate_in_video_iterator(
            inference_session,
            start_frame_idx=int(prompt_frame_idx),
            reverse=bool(reverse),
        )
        fallback_frame_idx = 0
        while True:
            started = time.perf_counter()
            try:
                output = next(iterator)
            except StopIteration:
                propagate_next_seconds += time.perf_counter() - started
                break
            propagate_next_seconds += time.perf_counter() - started
            propagated_outputs += 1
            frame_idx = int(getattr(output, "frame_idx", fallback_frame_idx))
            fallback_frame_idx += 1
            if frame_idx in seen:
                continue
            started = time.perf_counter()
            out_mask = postprocess_output_mask(np, torch, processor, inference_session, output, binarize)
            propagate_postprocess_seconds += time.perf_counter() - started
            if out_mask is None:
                continue
            started = time.perf_counter()
            bbox = common.mask_to_bbox(np, out_mask)
            propagate_bbox_seconds += time.perf_counter() - started
            frame_records.append(
                {
                    "frame_index": frame_idx,
                    "mask": out_mask,
                    "bbox_xyxy": bbox,
                }
            )
            seen.add(frame_idx)
            saved_output_frames += 1

    print_timer("initial_inference", initial_inference_seconds)
    print_timer("initial_postprocess", initial_postprocess_seconds)
    print_timer("propagate_next_total", propagate_next_seconds)
    print_timer("propagate_postprocess_total", propagate_postprocess_seconds)
    print_timer("bbox_total", propagate_bbox_seconds)
    print(
        "[sam3_tracking] "
        f"prompt_frame_idx={int(prompt_frame_idx)} reverse={bool(reverse)} "
        f"propagated_outputs={propagated_outputs} saved_frames={saved_output_frames}",
        flush=True,
    )

    return sorted(frame_records, key=lambda item: item["frame_index"]), {
        "tracking_prompt_type": tracking_prompt_type,
        "tracking_prompt_point_xy": prompt_point,
        "tracking_prompt_obj_id": int(obj_id),
        "tracking_uses_selected_mask_as_prompt": tracking_prompt_type == "mask_from_selected_candidate",
        "tracking_requested_prompt_type": prompt_type,
        "tracking_prompt_frame_idx": int(prompt_frame_idx),
        "tracking_reverse": bool(reverse),
    }
