"""Persist task targets and render VQA records exclusively from task IR."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

from vqa4vla.training.contract import training_prompt
from vqa4vla.training.rewards import verify_value


def target_item(identifier, images, question, target, metadata):
    if metadata.get("generation", {}).get("generator") not in {
        "scripted",
        "scripted_from_model_ir",
        "vlm",
    }:
        raise ValueError("Task target requires a declared IR generator")
    return {
        "id": identifier,
        "images": images,
        "question": question,
        "target": deepcopy(target),
        "metadata": deepcopy(metadata),
    }


def final_value(target):
    kind = target["type"]
    if kind == "choice":
        return target["correct_label"]
    if kind == "point_or_no_object" and target["expected_kind"] == "no_object":
        return target.get("accepted_text", ["No object"])[0]
    if kind in {"point", "point_or_no_object"}:
        points = target.get("points", [target["point"]] if "point" in target else [])
    elif kind == "traj2d":
        points = target["traj"]
    else:
        raise ValueError(f"Unsupported task target: {kind}")
    key = target.get("key", "point_2d")
    return json.dumps([{key: point} for point in points], separators=(",", ":"))


def render_target(item):
    if "answer" in item:
        raise ValueError("Task IR must not contain a serialized answer")
    # This is the only path from a typed IR target to a serialized final answer.
    value = final_value(item["target"])
    result = verify_value(value, item["target"])
    if not result["valid"] or not result["correct"]:
        raise ValueError(f"Invalid IR target: {item['id']}")
    return {
        "id": item["id"],
        "images": list(item["images"]),
        "messages": [
            {
                "role": "user",
                "content": training_prompt(
                    "\n".join(["<image>"] * len(item["images"]) + [item["question"]])
                ),
            }
        ],
        "answer": value,
        "reward_spec": deepcopy(item["target"]),
        "reward_model": {
            "style": "rule",
            "ground_truth": json.dumps(item["target"], separators=(",", ":")),
        },
        "metadata": deepcopy(item["metadata"]),
    }


def write_targets(root, items, name):
    root = Path(root).resolve()
    path = root / "ir" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if len({item["id"] for item in items}) != len(items):
        raise ValueError("Duplicate task IR IDs")
    for item in items:
        for image in item["images"]:
            if not (root / image).is_file():
                raise FileNotFoundError(image)
        if item["metadata"]["generation"]["generator"] == "vlm":
            generation = item["metadata"]["generation"]
            annotation = json.loads((root / generation["annotation_file"]).read_text())
            if (
                annotation["annotation"]["supported"] is not True
                or annotation["annotation"]["answer"] != item["target"]["correct_label"]
            ):
                raise ValueError("VLM target differs from its source IR")
    path.write_text(json.dumps({"schema_version": 1, "items": items}, indent=2) + "\n")
    return path


def render_file(path):
    path = Path(path).resolve()
    document = json.loads(path.read_text())
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = []
    for item in document["items"]:
        row = render_target(item)
        row["metadata"]["task_ir"] = {
            "file": str(Path("ir") / path.name),
            "id": item["id"],
            "sha256": sha,
        }
        rows.append(row)
    return rows


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(render_file(args.input), indent=2) + "\n")
