#!/usr/bin/env python3
"""Verify family coverage, evidence-backed labels, media, and answer contracts."""

import argparse
import json
from pathlib import Path

import cv2
from PIL import Image

from vqa4vla.robocasa.compile_robocasa_39 import FAMILIES
from vqa4vla.vqa_templates import short_trajectory, verify_template


def verify(root):
    ir = json.loads((root / "ir/episode_ir.json").read_text())
    rows = json.loads((root / "robocasa_39_vqa.json").read_text())
    assert {record["metadata"]["family"] for record in rows} == set(FAMILIES)
    assert len({record["id"] for record in rows}) == len(rows)
    for camera in ir["views"]:
        cap = cv2.VideoCapture(str(root / (camera + ".mp4")))
        assert cap.isOpened()
        assert (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        ) == (1280, 720)
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(ir["states"])
        cap.release()
    for record in rows:
        verify_template(record)
        assert record["messages"][0]["content"].count("<image>") == len(
            record["images"]
        )
        for path in record["images"]:
            with Image.open(root / path) as im:
                assert im.size == (1280, 720)
        reward_spec = record["reward_spec"]
        assert json.loads(record["reward_model"]["ground_truth"]) == reward_spec
        if reward_spec["type"] == "choice":
            assert (
                record["answer"] == reward_spec["correct_label"]
                and record["answer"] in reward_spec["labels"]
            )
        elif reward_spec.get("expected_kind") == "no_object":
            assert record["answer"] == "No object"
        else:
            answer = json.loads(record["answer"])
            points = [coordinate["point_2d"] for coordinate in answer]
            assert all(
                len(path) == 2 and all(0 <= coordinate <= 1000 for coordinate in path)
                for path in points
            )
            if reward_spec["type"] == "traj2d":
                assert (
                    points == reward_spec["traj"]
                    and len(points) == reward_spec["n_points"]
                )
            else:
                assert points == [reward_spec["point"]]
        evidence = record["metadata"]["evidence"]
        assert evidence["operator"]
        if reward_spec["type"] == "traj2d":
            expected, offsets = short_trajectory(
                ir["states"], evidence["context_frame"], evidence["view"]
            )
            assert reward_spec["traj"] == expected
            assert evidence["waypoint_frame_offsets"] == offsets
            assert record["images"] == [
                ir["states"][evidence["context_frame"]]["views"][evidence["view"]][
                    "image"
                ]
            ]
        if evidence["operator"] == "target_gripper_relation":
            assert (
                evidence["gripper_point"]
                == ir["states"][evidence["frame"]]["eef_2d"][evidence["view"]]
            )
        if evidence["operator"] == "physical_contact_projection":
            assert evidence["contact"] in ir["states"][evidence["frame"]]["contacts"]
            assert any("finger" in n for n in evidence["contact"]["geoms"])
            expected = ir["states"][evidence["frame"]]["contact_2d"][evidence["view"]][
                0
            ]
            assert reward_spec["point"] == expected
        if evidence["operator"] == "visible_instance_point":
            state = ir["states"][evidence["frame"]]
            camera = evidence.get("view") or max(
                ir["views"],
                key=lambda camera: (
                    state["views"][camera]["objects"].get("obj", {}).get("pixels", 0)
                ),
            )
            assert (
                reward_spec["point"]
                == state["views"][camera]["objects"][evidence["object"]]["point_2d"]
            )
    assert ir["states"][ir["anchors"]["grasp"]]["secure_grasp"]
    assert ir["states"][-1]["released_in_destination"]
    print(
        f"PASS: {len(rows)} VQA records, 39 families, two 1280x720 videos, {len(ir['states'])} frames per video, valid answers and evidence links."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.output.resolve())
