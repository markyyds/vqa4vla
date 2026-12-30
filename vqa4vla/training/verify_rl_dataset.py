#!/usr/bin/env python3
"""Verify a packaged RL dataset, its typed targets, and image hashes."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from vqa4vla.training.export_rl_dataset import checked_target, digest, load_records
from vqa4vla.training.rewards import score_response
from vqa4vla.vqa_templates import verify_template


def verify(dataset):
    root = dataset.resolve().parent
    manifest = json.loads((root / "manifest.json").read_text())
    rows = load_records(dataset)
    assert digest(dataset) == manifest["dataset_sha256"]
    assert len(rows) == manifest["record_count"]
    ids, duplicates, checked = set(), set(), set()
    families = defaultdict(set)
    for row in rows:
        assert row["id"] not in ids
        ids.add(row["id"])
        verify_template(row)
        checked_target(row, root)
        trace = row["metadata"]["task_ir"]
        assert manifest["task_irs"][trace["file"]] == trace["sha256"]
        source = row["data_source"]
        assert source in {"robocasa", "droid"}
        assert row["metadata"]["source"] == source
        families[source].add(row["metadata"]["family"])
        generation = row["metadata"].get("generation", {})
        if row["metadata"].get("example_origin") == "raw_episode_demo":
            assert generation.get("generator") in {
                "scripted",
                "scripted_from_model_ir",
                "vlm",
            }
        grounding = generation.get("grounding_trace")
        if grounding:
            assert json.loads(grounding["response"]) == grounding["annotation"]
            index = grounding["selected_image_index"] - 1
            assert (
                json.loads(grounding["selection_response"])["image_index"] == index + 1
            )
            assert (
                grounding["image_sha256"][index] == row["metadata"]["image_sha256"][0]
            )
            assert row["reward_spec"]["point"] == [
                round(v) for v in grounding["annotation"]["point_2d"]
            ]
            inputs = list(zip(grounding["images"], grounding["image_sha256"]))
            inputs.append(
                (grounding["selection_input"], grounding["selection_input_sha256"])
            )
            for filename, sha in inputs:
                assert (
                    digest(root / filename) == sha == manifest["annotations"][filename]
                )
                with Image.open(root / filename) as image:
                    image.load()
        if generation.get("generator") == "vlm":
            annotation_file = generation["annotation_file"]
            annotation_path = root / annotation_file
            assert digest(annotation_path) == manifest["annotations"][annotation_file]
            annotation = json.loads(annotation_path.read_text())
            assert (
                digest(root / annotation["model_input"])
                == annotation["model_input_sha256"]
                == manifest["annotations"][annotation["model_input"]]
            )
            with Image.open(root / annotation["model_input"]) as model_image:
                model_image.load()
            assert json.loads(annotation["response"]) == annotation["annotation"]
            assert annotation["annotation"]["supported"] is True
            assert annotation["annotation"]["answer"] == row["answer"]
            assert annotation["image_sha256"] == row["metadata"]["image_sha256"]
        prompt = "\n".join(message["content"] for message in row["messages"])
        assert all(message["role"] != "assistant" for message in row["messages"])
        assert prompt.count("<image>") == len(row["images"])
        assert "<answer></answer>" in prompt
        assert json.loads(row["reward_model"]["ground_truth"]) == row["reward_spec"]
        assert (
            score_response(f"<answer>{row['answer']}</answer>", row["reward_spec"]) == 1
        )
        fingerprint = (tuple(row["metadata"]["image_sha256"]), prompt, row["answer"])
        assert fingerprint not in duplicates
        duplicates.add(fingerprint)
        for image, sha in zip(
            row["images"], row["metadata"]["image_sha256"], strict=True
        ):
            path = root / image
            assert not Path(image).is_absolute() and root in path.resolve().parents
            assert manifest["images"][image] == sha == digest(path)
            if image not in checked:
                with Image.open(path) as decoded:
                    decoded.load()
                checked.add(image)
    assert checked == set(manifest["images"])
    assert (
        dict(Counter(row["data_source"] for row in rows)) == manifest["source_counts"]
    )
    assert {s: sorted(f) for s, f in families.items()} == manifest["families"]
    print(
        f"PASS: {len(rows)} records; {dict(manifest['source_counts'])}; {len(checked)} readable images; valid typed rewards and unique records."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "output/rl_training/rl_vqa.json",
    )
    verify(parser.parse_args().dataset)


if __name__ == "__main__":
    main()
