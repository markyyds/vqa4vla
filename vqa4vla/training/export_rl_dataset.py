#!/usr/bin/env python3
"""Export source-tagged VQA records and their images into one RL dataset."""

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

from vqa4vla.task_ir import render_target
from vqa4vla.training.contract import training_prompt
from vqa4vla.training.rewards import verify_value
from vqa4vla.vqa_templates import verify_template

REPO = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_records(path):
    if path.suffix == ".jsonl":
        return [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
    value = json.loads(path.read_text())
    if not isinstance(value, list):
        raise ValueError(f"Expected a record array: {path}")
    return value


def checked_target(row, root):
    trace = row["metadata"].get("task_ir")
    if not trace:
        raise ValueError("Every VQA requires source task IR")
    path = root / trace["file"]
    if digest(path) != trace["sha256"]:
        raise ValueError("Task IR hash mismatch")
    items = json.loads(path.read_text())["items"]
    matches = [item for item in items if item["id"] == trace["id"]]
    if len(matches) != 1:
        raise ValueError("Task IR item is missing or ambiguous")
    item = deepcopy(matches[0])
    rendered = render_target(item)
    for field in ("images", "messages", "answer", "reward_spec", "reward_model"):
        if row[field] != rendered[field]:
            raise ValueError(f"VQA differs from task IR: {field}")
    return item


def export(inputs, output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    records, inputs_manifest, images_manifest = [], [], {}
    annotations_manifest = {}
    task_irs_manifest = {}
    ids, fingerprints = set(), set()
    for path in inputs:
        path = path.resolve()
        inputs_manifest.append({"file": path.name, "sha256": digest(path)})
        for original in load_records(path):
            verify_template(original)
            item = checked_target(original, path.parent)
            row = deepcopy(original)
            if not row.get("images") or not row.get("messages"):
                raise ValueError("Each record requires images and prompt messages")
            metadata = row["metadata"]
            source = metadata.get(
                "source_dataset", metadata.get("source", "")
            ).casefold()
            if source == "robocasa_core":
                metadata["source_subset"] = source
                source = "robocasa"
            if source not in {"droid", "robocasa"}:
                raise ValueError(f"Unknown source: {row['id']}")
            row["id"] = source + "__" + row["id"]
            if row["id"] in ids:
                raise ValueError(f"Duplicate ID: {row['id']}")
            ids.add(row["id"])
            row["data_source"] = source
            metadata["source"] = source
            metadata["source_dataset"] = "DROID" if source == "droid" else "RoboCasa"
            metadata["example_origin"] = "raw_episode_demo"
            copied = []
            hashes = []
            for image in row["images"]:
                image_path = path.parent / image
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)
                sha = digest(image_path)
                relative = Path("images") / source / (sha + image_path.suffix.lower())
                destination = output / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.exists():
                    shutil.copyfile(image_path, destination)
                if digest(destination) != sha:
                    raise ValueError(f"Corrupt packaged image: {relative}")
                copied.append(relative.as_posix())
                hashes.append(sha)
                images_manifest[relative.as_posix()] = sha
            row["images"] = copied
            metadata["image_sha256"] = hashes
            generation = metadata.get("generation", {})
            grounding = generation.get("grounding_trace")
            if grounding:
                if json.loads(grounding["response"]) != grounding["annotation"]:
                    raise ValueError("Grounding differs from model response")
                selection = json.loads(grounding["selection_response"])
                index = grounding["selected_image_index"] - 1
                if (
                    selection["image_index"] != index + 1
                    or grounding["image_sha256"][index] != hashes[0]
                ):
                    raise ValueError("Grounding selected image mismatch")
                expected = [round(v) for v in grounding["annotation"]["point_2d"]]
                if row["reward_spec"]["point"] != expected:
                    raise ValueError("Point differs from fresh grounding IR")
                grounding_inputs = list(
                    zip(grounding["images"], grounding["image_sha256"])
                )
                grounding_inputs.append(
                    (grounding["selection_input"], grounding["selection_input_sha256"])
                )
                packaged = []
                for filename, sha in grounding_inputs:
                    src = path.parent / filename
                    if digest(src) != sha:
                        raise ValueError("Grounding input hash mismatch")
                    relative = Path("annotations") / source / (sha + src.suffix)
                    (output / relative).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, output / relative)
                    annotations_manifest[relative.as_posix()] = sha
                    packaged.append(relative.as_posix())
                grounding["images"] = packaged[:-1]
                grounding["selection_input"] = packaged[-1]
            if generation.get("generator") == "vlm":
                annotation_path = path.parent / generation["annotation_file"]
                annotation = json.loads(annotation_path.read_text())
                if annotation["image_sha256"] != hashes:
                    raise ValueError("Annotation images do not match VQA inputs")
                if annotation["annotation"]["answer"] != row["answer"]:
                    raise ValueError("VLM annotation differs from emitted answer")
                relative = (
                    Path("annotations")
                    / source
                    / (generation["request_sha256"] + ".json")
                )
                model_input_path = path.parent / annotation["model_input"]
                if digest(model_input_path) != annotation["model_input_sha256"]:
                    raise ValueError("VLM model input hash mismatch")
                packaged_input = relative.with_name(relative.stem + "_input.jpg")
                (output / packaged_input).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(model_input_path, output / packaged_input)
                annotation["model_input"] = packaged_input.as_posix()
                annotations_manifest[packaged_input.as_posix()] = digest(
                    output / packaged_input
                )
                annotation["images"] = copied
                destination = output / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(json.dumps(annotation, indent=2) + "\n")
                generation["annotation_file"] = relative.as_posix()
                annotations_manifest[relative.as_posix()] = digest(destination)
            item["images"] = copied
            item["metadata"]["generation"] = deepcopy(generation)
            item_bytes = (
                json.dumps({"schema_version": 1, "items": [item]}, indent=2) + "\n"
            ).encode()
            item_sha = hashlib.sha256(item_bytes).hexdigest()
            relative_ir = Path("task_ir") / source / (item_sha + ".json")
            (output / relative_ir).parent.mkdir(parents=True, exist_ok=True)
            (output / relative_ir).write_bytes(item_bytes)
            metadata["task_ir"] = {
                "file": relative_ir.as_posix(),
                "id": item["id"],
                "sha256": item_sha,
            }
            task_irs_manifest[relative_ir.as_posix()] = item_sha
            for message in row["messages"]:
                if message["role"] == "assistant":
                    raise ValueError("RL prompts must not include the reference answer")
                if message["role"] == "user":
                    message["content"] = training_prompt(message["content"])
            prompt = "\n".join(x["content"] for x in row["messages"])
            if prompt.count("<image>") != len(copied):
                raise ValueError(f"Image marker count: {row['id']}")
            if json.loads(row["reward_model"]["ground_truth"]) != row["reward_spec"]:
                raise ValueError(f"Reward target mismatch: {row['id']}")
            result = verify_value(row["answer"], row["reward_spec"])
            if not result["valid"] or not result["correct"]:
                raise ValueError(f"Reference answer fails verifier: {row['id']}")
            fingerprint = (tuple(hashes), prompt, row["answer"])
            if fingerprint in fingerprints:
                raise ValueError(f"Exact image/question/answer duplicate: {row['id']}")
            fingerprints.add(fingerprint)
            records.append(row)
    sources = Counter(x["data_source"] for x in records)
    families = defaultdict(set)
    for row in records:
        families[row["data_source"]].add(row["metadata"]["family"])
    dataset = output / "rl_vqa.json"
    dataset.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n")
    manifest = {
        "record_count": len(records),
        "source_counts": dict(sorted(sources.items())),
        "families": {s: sorted(f) for s, f in sorted(families.items())},
        "reward_types": dict(Counter(x["reward_spec"]["type"] for x in records)),
        "dataset_sha256": digest(dataset),
        "inputs": inputs_manifest,
        "images": dict(sorted(images_manifest.items())),
        "annotations": dict(sorted(annotations_manifest.items())),
        "task_irs": dict(sorted(task_irs_manifest.items())),
        "image_path_base": "directory containing rl_vqa.json",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported {len(records)} RL records: {dict(sources)}; {dataset}")
    return records


def load_dataset(path):
    """Resolve portable image paths for a trainer without changing the JSON."""
    path = Path(path).resolve()
    rows = load_records(path)
    for row in rows:
        row["images"] = [
            str((path.parent / image).resolve()) for image in row["images"]
        ]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
        help="Repeat to merge input JSON/JSONL files",
    )
    parser.add_argument("--output", type=Path, default=REPO / "output/rl_training")
    args = parser.parse_args()
    export(args.input, args.output)


if __name__ == "__main__":
    main()
