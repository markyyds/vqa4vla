"""Generate evidence-backed semantic labels through a served VLM."""

import base64
import hashlib
import json
import os
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw


def contact_sheet(paths, output):
    tiles = []
    for i, path in enumerate(paths, 1):
        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail((768, 432))
            tile = Image.new("RGB", (768, 462), "white")
            tile.paste(image, ((768 - image.width) // 2, 30))
            ImageDraw.Draw(tile).text((12, 8), f"Image {i}", fill="black")
            tiles.append(tile)
    columns = min(2, len(tiles))
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * 768, rows * 462), "white")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % columns) * 768, (i // columns) * 462))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=95)


class SemanticAnnotator:
    def __init__(self, root, model=None, endpoint=None):
        self.root = Path(root).resolve()
        self.model = model or os.environ.get("VLM_MODEL")
        self.endpoint = (
            endpoint or os.environ.get("VLM_URL", "http://127.0.0.1:8000/v1")
        ).rstrip("/")
        if not self.model:
            raise ValueError("Semantic label generation requires VLM_MODEL")

    def choose(self, family, images, question, options):
        labels = [chr(65 + i) for i in range(len(options))]
        prompt = (
            "Annotate the following visual question from the numbered panels. "
            "Each Image N panel is one supplied image, in the original order. "
            "Use only visible evidence and the task instruction. Do not assume task "
            "success merely because an instruction is present. Seeing an object near "
            "a gripper does not establish that it is held securely. Object movement "
            "does not establish that the instructed goal was achieved. Describe "
            "only the visible relation or change. For next-action "
            "prediction, infer the next action from the supplied context. "
            "Return JSON with exactly answer, supported, and evidence. answer must "
            "be one option letter; supported must be a boolean; evidence must "
            "describe the visual basis. If the images do not support any option, "
            "set supported to false. No annotation has been provided to you.\n"
            + question
            + "\n"
            + "\n".join(f"({label}) {text}" for label, text in zip(labels, options))
        )
        paths = [
            (Path(p) if Path(p).is_absolute() else self.root / p).resolve()
            for p in images
        ]
        hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
        request_hash = hashlib.sha256(
            json.dumps(
                [self.model, self.endpoint, prompt, hashes, "numbered-sheet-v1"]
            ).encode()
        ).hexdigest()
        output = (
            self.root
            / "ir/vlm_semantic_labels"
            / (hashlib.sha256(family.encode()).hexdigest()[:16] + ".json")
        )
        cached = json.loads(output.read_text()) if output.is_file() else None
        if cached and cached.get("request_sha256") == request_hash:
            record = cached
        else:
            model_input = output.with_name(output.stem + "_input.jpg")
            contact_sheet(paths, model_input)
            encoded = base64.b64encode(model_input.read_bytes()).decode()
            content = [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                },
            ]
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0,
                "max_tokens": 512,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_object"},
            }
            headers = {"Content-Type": "application/json"}
            if os.environ.get("VLM_API_KEY"):
                headers["Authorization"] = "Bearer " + os.environ["VLM_API_KEY"]
            request = urllib.request.Request(
                self.endpoint + "/chat/completions",
                data=json.dumps(payload).encode(),
                headers=headers,
            )
            with urllib.request.urlopen(request, timeout=180) as response:
                raw = json.loads(response.read())["choices"][0]["message"]["content"]
            parsed = json.loads(raw)
            record = {
                "family": family,
                "generator": "vlm",
                "request_sha256": request_hash,
                "question": question,
                "options": dict(zip(labels, options)),
                "images": [str(p.relative_to(self.root)) for p in paths],
                "image_sha256": hashes,
                "model_input": str(model_input.relative_to(self.root)),
                "model_input_sha256": hashlib.sha256(
                    model_input.read_bytes()
                ).hexdigest(),
                "response": raw,
                "annotation": parsed,
            }
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(record, indent=2) + "\n")
        if (
            hashlib.sha256((self.root / record["model_input"]).read_bytes()).hexdigest()
            != record["model_input_sha256"]
        ):
            raise ValueError(
                "Stored model input hash differs from the annotation trace"
            )
        if json.loads(record["response"]) != record["annotation"]:
            raise ValueError("Stored annotation differs from the model response")
        annotation = record["annotation"]
        if (
            annotation.get("supported") is not True
            or annotation.get("answer") not in labels
            or not isinstance(annotation.get("evidence"), str)
            or not annotation["evidence"].strip()
        ):
            raise ValueError(
                f"VLM did not produce a supported label for {family}; see {output}"
            )
        return options[labels.index(annotation["answer"])], {
            "generator": "vlm",
            "annotation_file": str(output.relative_to(self.root)),
            "request_sha256": request_hash,
            "image_sha256": hashes,
            "evidence": annotation["evidence"],
        }


def ground_final_target(root, sampled, target, model=None, endpoint=None):
    """Relocalize a target across final views rather than trust a stale track."""
    root = Path(root)
    views = sorted(sampled)
    images = [sampled[v]["images"][-1] for v in views]
    paths = [Path(p) if Path(p).is_absolute() else root / p for p in images]
    prompt = (
        f"Locate the {target} in the final camera views. Select a panel where "
        "the object itself is visible. Do not select the gripper, cables, or an "
        "intended placement location without the object. Return JSON with "
        "image_index (1-based), point_2d (x,y in [0,1000] relative to that "
        "panel's original image), and evidence describing the visible object. "
        "If the object is not visible in any view, use image_index 0 and point_2d null."
    )
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    annotator = SemanticAnnotator(root, model, endpoint)
    request_hash = hashlib.sha256(
        json.dumps([prompt, hashes, annotator.model]).encode()
    ).hexdigest()
    output = root / "ir/final_target_grounding.json"
    if output.exists():
        trace = json.loads(output.read_text())
        if trace.get("request_sha256") != request_hash:
            trace = None
    else:
        trace = None
    if trace is None:
        sheet = output.with_suffix(".jpg")
        contact_sheet(paths, sheet)
        content = [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/jpeg;base64,"
                    + base64.b64encode(sheet.read_bytes()).decode()
                },
            },
        ]
        payload = {
            "model": annotator.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "max_tokens": 512,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_object"},
        }
        headers = {"Content-Type": "application/json"}
        if os.environ.get("VLM_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["VLM_API_KEY"]
        request = urllib.request.Request(
            annotator.endpoint + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers=headers,
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            raw = json.loads(response.read())["choices"][0]["message"]["content"]
        selection = json.loads(raw)
        selected = selection.get("image_index")
        if not isinstance(selected, int) or not 1 <= selected <= len(paths):
            raise ValueError("Final target is not visible in supplied views")
        point_prompt = (
            f"Point to the visible {target} in this image. Return JSON with "
            "point_2d (x,y normalized to [0,1000] over this entire image) and evidence. "
            "Locate the object itself, not the gripper, cables, or an empty goal region."
        )
        payload["messages"][0]["content"] = [
            {"type": "text", "text": point_prompt},
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/jpeg;base64,"
                    + base64.b64encode(paths[selected - 1].read_bytes()).decode()
                },
            },
        ]
        request = urllib.request.Request(
            annotator.endpoint + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers=headers,
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            point_raw = json.loads(response.read())["choices"][0]["message"]["content"]
        point_annotation = json.loads(point_raw)
        trace = {
            "request_sha256": request_hash,
            "prompt": point_prompt,
            "selection_prompt": prompt,
            "selection_response": raw,
            "image_sha256": hashes,
            "images": [str(p.relative_to(root)) for p in paths],
            "selection_input": str(sheet.relative_to(root)),
            "selection_input_sha256": hashlib.sha256(sheet.read_bytes()).hexdigest(),
            "selected_image_index": selected,
            "response": point_raw,
            "annotation": point_annotation,
        }
        output.write_text(json.dumps(trace, indent=2) + "\n")
    annotation = trace["annotation"]
    if json.loads(trace["response"]) != annotation:
        raise ValueError("Final grounding differs from model response")
    index, point = trace["selected_image_index"], annotation.get("point_2d")
    if not isinstance(index, int) or not 1 <= index <= len(views):
        raise ValueError("Final target is not visible in supplied views")
    if (
        not isinstance(point, list)
        or len(point) != 2
        or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1000
            for v in point
        )
    ):
        raise ValueError("Invalid final target coordinates")
    view = views[index - 1]
    return {
        "view": view,
        "image": images[index - 1],
        "sample_index": len(sampled[view]["images"]) - 1,
        "point": [round(v) for v in point],
        "model_trace": trace,
    }
