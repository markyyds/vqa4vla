#!/usr/bin/env python3
"""Compile RoboCasa VQA family prompts and reward labels from episode IR."""

import argparse
import hashlib
import html
import json
import math
import random
from pathlib import Path

from vqa4vla.geometry import point_spec
from vqa4vla.robocasa.robocasa_rules import phase, remaining_plan, task_roles
from vqa4vla.task_ir import render_file, target_item, write_targets
from vqa4vla.vqa_templates import (
    POINT_OUTPUT,
    presence_question,
    short_trajectory,
    trajectory_question,
)

FAMILIES = """ContactDecide
PIO|S1 referred-object localization|bbox
PIO|S1 referred-object localization|point
PIO|S2 task-driven pointing|point
PartAfford|demonstrated contact affordance|point
PixMo-Points|present-instance pointing|bbox
PixMo-Points|present-instance pointing|point
PointBench|affordable|point
PointBench|reasoning|point
PointBench|spatial|bbox
PointBench|spatial|point
PointBench|steerable|point
Q3_secure_grasp_status
Q4_task_completion_status
RefSpatial-Bench|location|point
RefSpatial-Bench|placement|point
RoboAfford|object affordance recognition|point
RoboAfford|spatial affordance localization|point
RoboRefIt|referring-expression grounding|bbox
RoboRefIt|referring-expression grounding|point
RoboSpatial-Home|configuration|bbox
Success_Task
VABench-Point|destination spatial affordance|point
action_consequence
balanced present-absent localization
configuration
continuous_trajectory_eval_format/sharerobot_trajectory_variable_point_format
continuous_trajectory_eval_format/vabench_visual_trace_8point_format
demonstrated_contact_affordance
destination_point
future_prediction
immediate_planning
immediate_planning_with_context
multi_view_phase_consistency
multi_view_reasoning
multi_view_task_consistency
object_reference
relational_contact_placement
remaining_long_horizon_planning""".splitlines()
assert len(FAMILIES) == 39


def write_gallery(root, rows):
    cards = []
    for record in rows:
        spec = record["reward_spec"]
        pictures = []
        for path in record["images"]:
            overlay = ""
            if len(record["images"]) == 1 and "point" in spec:
                x, y = spec["point"]
                overlay = f'<circle cx="{x}" cy="{y}" r="9" fill="#ff3b30" stroke="white" stroke-width="3"/>'
            if spec["type"] == "traj2d":
                coords = " ".join(f"{x},{y}" for x, y in spec["traj"])
                overlay = f'<polyline points="{coords}" fill="none" stroke="#ff3b30" stroke-width="4"/>'
            pictures.append(
                f'<div class="picture"><img src="{html.escape(path)}" loading="lazy"><svg viewBox="0 0 1000 1000" preserveAspectRatio="none">{overlay}</svg></div>'
            )
        question = record["messages"][0]["content"].replace("<image>", "").strip()
        cards.append(
            "<article><h2>"
            + html.escape(record["metadata"]["family"])
            + '</h2><div class="images">'
            + "".join(pictures)
            + "</div><pre>"
            + html.escape(question)
            + "</pre><strong>Answer</strong><pre>"
            + html.escape(record["answer"])
            + "</pre><details><summary>IR evidence</summary><pre>"
            + html.escape(json.dumps(record["metadata"]["evidence"], indent=2))
            + "</pre></details></article>"
        )
    template = Path(__file__).resolve().parents[2] / "examples/templates" / "episode_gallery.html"
    page = template.read_text().replace("{{cards}}", "".join(cards))
    (root / "index.html").write_text(page)


def compile_episode(root):
    ir = json.loads((root / "ir/episode_ir.json").read_text())
    rows = []
    states = ir["states"]
    other, view = ir["views"]
    anchors = ir["anchors"]
    target, source, destination = [
        ir["objects"][k] for k in ("obj", "obj_container", "container")
    ]
    instruction = ir["instruction"]
    target, source, destination = task_roles(instruction, ir["objects"])

    def best_view(i):
        return max(
            ir["views"],
            key=lambda v: (
                states[i]["views"][v]["objects"].get("obj", {}).get("pixels", 0)
            ),
        )

    def frame_image(i, v=None):
        return states[i]["views"][v or best_view(i)]["image"]

    def visible_point(i, obj="obj", v=None):
        v = v or best_view(i)
        instance = states[i]["views"][v]["objects"].get(obj)
        if not instance or instance["pixels"] < 100:
            raise ValueError(f"Insufficient visible evidence: frame {i}, {obj}, {v}")
        return instance["point_2d"]

    def add_record(family, images, question, spec, evidence):
        rows.append(
            target_item(
                ir["episode_id"] + "__" + family,
                images,
                question,
                spec,
                {
                    "family": family,
                    "episode_id": ir["episode_id"],
                    "source_dataset": "RoboCasa",
                    "label_source": "raw simulation state and rendered instance/depth IR",
                    "build_version": "episode-demo-v4",
                    "generation": {
                        "generator": "scripted",
                        "rule": evidence["operator"],
                    },
                    "evidence": evidence,
                },
            )
        )

    def add_point(family, i, question, obj="obj", coordinates=None, evidence=None):
        coordinates = visible_point(i, obj) if coordinates is None else coordinates
        if not all(0 <= a <= 1000 for a in coordinates):
            raise ValueError(f"Offscreen point {family}: {coordinates}")
        add_record(
            family,
            [frame_image(i)],
            question + " " + POINT_OUTPUT,
            point_spec(coordinates),
            evidence
            or {
                "operator": "visible_instance_point",
                "frame": i,
                "object": obj,
                "view": best_view(i),
            },
        )

    def add_choice(family, indices, question, options, correct, evidence, views=None):
        options = list(options)
        seed = hashlib.sha256((ir["episode_id"] + family).encode()).digest()
        random.Random(int.from_bytes(seed, "big")).shuffle(options)
        labels = [chr(65 + j) for j in range(len(options))]
        answer = labels[options.index(correct)]
        images = [
            frame_image(i, v)
            for i, v in zip(indices, views or [best_view(i) for i in indices])
        ]
        add_record(
            family,
            images,
            question
            + "\n"
            + "\n".join(f"({label}) {option}" for label, option in zip(labels, options))
            + "\nAnswer with the option letter.",
            {
                "type": "choice",
                "correct_label": answer,
                "labels": labels,
                "strict_schema": {"kind": "choice_label", "labels": labels},
            },
            evidence,
        )

    first = anchors["initial"]
    last = anchors["final"]
    grasp = anchors["grasp"]
    contact = anchors["contact"]
    placed = anchors["placed"]
    # These prompts refer to the same visible object.
    objects = {
        "object_reference": f"Point to the visible {target}.",
        "PIO|S1 referred-object localization|bbox": f"Point to the {target} on the {source}.",
        "PIO|S1 referred-object localization|point": f"Point to the {target} that must be picked up.",
        "RoboRefIt|referring-expression grounding|bbox": f"Point to the food resting on the {source} that must go into the {destination}.",
        "RoboRefIt|referring-expression grounding|point": f'Point to the object described by "the {target} on the {source}".',
        "PixMo-Points|present-instance pointing|bbox": f"Point to the visible {target}, one point per instance.",
        "PixMo-Points|present-instance pointing|point": f"Locate the single visible {target}.",
        "PointBench|steerable|point": f"Ignore the {destination}; point to the {target} on the {source}.",
        "PointBench|reasoning|point": f'Which object must move to satisfy "{instruction}"? Point to it.',
    }
    for family, question in objects.items():
        add_point(family, first, question)
    a, b = visible_point(first), visible_point(first, "container")
    relation = (
        ("left of" if a[0] < b[0] else "right of")
        if abs(a[0] - b[0]) > abs(a[1] - b[1])
        else ("above" if a[1] < b[1] else "below")
    )
    for family in ("PointBench|spatial|bbox", "PointBench|spatial|point"):
        add_point(
            family,
            first,
            (
                f"Locate the {target} that appears {relation} the {destination}."
                if family.endswith("|bbox")
                else f"Point to the {target} positioned {relation} the {destination} in this image."
            ),
        )
    add_point(
        "RefSpatial-Bench|location|point",
        first,
        f"Point to the food that starts on the {source} and is {relation} the {destination} in this image.",
    )
    for family, question in {
        "PIO|S2 task-driven pointing|point": f'For "{instruction}", point to the destination receptacle.',
        "VABench-Point|destination spatial affordance|point": f"Point to the receptacle where the {target} should be placed.",
        "destination_point": f"{instruction} Identify the final destination region where the object should be placed. Do not mark the source object.",
        "RoboAfford|spatial affordance localization|point": f"Point to the receiving receptacle for the {target}.",
        "RefSpatial-Bench|placement|point": f"Point to the {destination}, the placement destination for the {target}.",
    }.items():
        add_point(family, first, question, obj="container")
    # Project the recorded finger-object contact into the selected camera.
    contacts = states[contact]["contacts"]
    physical = [c for c in contacts if any("finger" in n for n in c["geoms"])]
    if not physical:
        raise ValueError("Missing physical finger contact")
    coordinates = states[contact]["contact_2d"][best_view(contact)][0]
    contact_questions = {
        "PartAfford|demonstrated contact affordance|point": f"Point to the demonstrated finger contact region used to grasp the {target}.",
        "PointBench|affordable|point": f"Locate the region of the {target} used for the demonstrated grasp.",
        "RoboAfford|object affordance recognition|point": f"Where do the fingers interact with the {target}? Return the demonstrated contact location.",
        "demonstrated_contact_affordance": f'Given the task "{instruction}", point to the demonstrated interaction target.',
        "relational_contact_placement": f"Locate the physical contact between the gripper fingers and the {target}.",
    }
    for family in (
        "PartAfford|demonstrated contact affordance|point",
        "PointBench|affordable|point",
        "RoboAfford|object affordance recognition|point",
        "demonstrated_contact_affordance",
        "relational_contact_placement",
    ):
        add_point(
            family,
            contact,
            contact_questions[family],
            coordinates=coordinates,
            evidence={
                "operator": "physical_contact_projection",
                "frame": contact,
                "contact": physical[0],
                "view": best_view(contact),
            },
        )
    add_point(
        "RoboSpatial-Home|configuration|bbox",
        last,
        f"Point to the {target} after demonstrated placement.",
    )
    gripper = states[first]["eef_2d"][best_view(first)]
    if gripper is None:
        raise ValueError("Configuration needs a projected gripper position")
    target_point = visible_point(first)
    dx, dy = [target_point[d] - gripper[d] for d in (0, 1)]
    configuration = (
        ("right of" if dx > 0 else "left of")
        if abs(dx) >= abs(dy)
        else ("below" if dy > 0 else "above")
    )
    add_choice(
        "configuration",
        [first],
        "Which target/gripper configuration is shown?",
        [
            f"the {target} is {direction} the robot gripper"
            for direction in ("left of", "right of", "above", "below")
        ],
        f"the {target} is {configuration} the robot gripper",
        {
            "operator": "target_gripper_relation",
            "frame": first,
            "target_point": target_point,
            "gripper_point": gripper,
            "view": best_view(first),
        },
    )
    for family, i, question, flag in [
        (
            "ContactDecide",
            grasp,
            f"Are the fingers contacting the {target}?",
            any(states[grasp]["finger_contact"]),
        ),
        (
            "Q3_secure_grasp_status",
            grasp,
            f"Is the {target} engaged by both opposing fingers?",
            states[grasp]["secure_grasp"],
        ),
        (
            "Q4_task_completion_status",
            last,
            f"Has the {target} been released onto the {destination}?",
            states[last]["released_in_destination"],
        ),
        (
            "Success_Task",
            last,
            f'Based on these frames of one robot execution, was the task "{instruction}" completed successfully?',
            states[last]["released_in_destination"],
        ),
    ]:
        add_choice(
            family,
            [i],
            question,
            ["Yes", "No"],
            "Yes" if flag else "No",
            {
                "operator": "contact_and_release",
                "frame": i,
                "contacts": states[i]["contacts"],
                "finger_contact": states[i]["finger_contact"],
                "criterion": ir["success_criterion"],
            },
        )
    # Select a negative class absent from both metadata and referenced assets.
    add_record(
        "balanced present-absent localization",
        [frame_image(first)],
        presence_question(target),
        {
            "type": "point_or_no_object",
            "expected_kind": "point",
            "point": visible_point(first),
            "tol": 40,
            "key": "point_2d",
            "strict_schema": {
                "kind": "point_list_or_no_object",
                "point_key": "point_2d",
                "length": 1,
                "coordinate_dim": 2,
                "coordinate_min": 0,
                "coordinate_max": 1000,
                "allow_no_object": True,
                "accepted_text": ["No object"],
            },
        },
        {"operator": "visible_instance_point", "frame": first, "object": "obj"},
    )
    absent = next(
        c
        for c in ("pineapple", "apple", "banana")
        if c not in ir["objects"].values()
        and not any("/" + c + "/" in p for p in ir["source_manifest"]["assets"])
    )
    add_record(
        "balanced present-absent localization",
        [frame_image(first)],
        presence_question(absent),
        {
            "type": "point_or_no_object",
            "expected_kind": "no_object",
            "accepted_text": ["No object"],
            "strict_schema": {
                "kind": "point_list_or_no_object",
                "point_key": "point_2d",
                "coordinate_dim": 2,
                "allow_no_object": True,
                "accepted_text": ["No object"],
            },
        },
        {
            "operator": "scene_object_absence",
            "frame": first,
            "queried_class": absent,
            "scene_classes": list(ir["objects"].values()),
            "asset_manifest": "ir/episode_ir.json#source_manifest",
        },
    )
    rows[-1]["id"] += "__absent"
    for family, count in [
        ("immediate_planning", 1),
        ("immediate_planning_with_context", 2),
        ("remaining_long_horizon_planning", 3),
    ]:
        indices = [i for i in ir["sampled_indices"] if i < contact][:count]
        if not indices:
            indices = [first]
        context_state = states[indices[-1]]
        planned = remaining_plan(context_state, target, destination)
        options = [
            planned,
            f"leave the {target} on the {source}",
            f"move the {destination} to the {source}",
            f"open the {destination}",
        ]
        add_choice(
            family,
            indices,
            f'Given "{instruction}", which sequence remains to be performed?',
            options,
            planned,
            {
                "operator": "state_conditioned_pick_place_planner",
                "context_frame": indices[-1],
                "phase": phase(context_state),
                "finger_contact": context_state["finger_contact"],
                "secure_grasp": context_state["secure_grasp"],
                "released_in_destination": context_state["released_in_destination"],
                "frames": indices,
                "instruction": instruction,
                "demonstrated_contact": contact,
                "demonstrated_placement": placed,
            },
        )
    future = f"The {target} will move from the {source} into the {destination}."
    add_choice(
        "future_prediction",
        [first],
        f'If the demonstrated task "{instruction}" succeeds, what will happen?',
        [
            future,
            f"The {target} will stay on the {source}.",
            f"The {destination} will leave the stove.",
            "The robot will open a drawer.",
        ],
        future,
        {"operator": "instruction_conditioned_goal", "instruction": instruction},
    )
    initial_position = states[first]["objects"]["obj"]
    final_position = states[last]["objects"]["obj"]
    # The consequence is supported by simulator displacement and destination contact.
    if (
        not states[last]["released_in_destination"]
        or math.dist(initial_position, final_position) <= 1e-6
    ):
        raise ValueError("No supported pick-and-place consequence in simulator IR")
    consequence = f"The {target} moved from the {source} to the {destination}."
    add_choice(
        "action_consequence",
        [first, last],
        "What changed from the first image to the second?",
        [
            consequence,
            f"The {target} stayed on the {source}.",
            f"The {destination} was opened.",
            "The robot left the kitchen.",
        ],
        consequence,
        {
            "operator": "object_displacement_and_destination_contact",
            "initial": states[first]["objects"],
            "final": states[last]["objects"],
            "released_in_destination": states[last]["released_in_destination"],
        },
    )
    pair_first = max(
        (i for i in ir["sampled_indices"] if i < contact),
        key=lambda i: min(
            states[i]["views"][v]["objects"].get("obj", {}).get("pixels", 0)
            for v in ir["views"]
        ),
    )
    pair_grasp = max(
        (i for i in ir["sampled_indices"] if states[i]["secure_grasp"]),
        key=lambda i: min(
            states[i]["views"][v]["objects"].get("obj", {}).get("pixels", 0)
            for v in ir["views"]
        ),
    )
    for i in (pair_first, pair_grasp):
        for v in ir["views"]:
            visible_point(i, v=v)
    add_choice(
        "multi_view_reasoning",
        [pair_first, pair_first],
        "What task do these synchronized views support?",
        [instruction, "Open a cabinet.", "Turn on the faucet.", "Close a drawer."],
        instruction,
        {
            "operator": "synchronized_views_and_instruction",
            "frames": [pair_first, pair_first],
        },
        [view, other],
    )
    add_choice(
        "multi_view_task_consistency",
        [pair_grasp, pair_grasp],
        f"Are the two views consistent with grasping the same {target}?",
        ["Yes", "No"],
        "Yes" if states[pair_grasp]["secure_grasp"] else "No",
        {"operator": "shared_object_identity_and_contact", "frame": pair_grasp},
        [view, other],
    )
    phase_text = {
        "holding": f"holding the {target} between the fingers",
        "contact": f"establishing contact with the {target}",
        "approach": f"approaching the untouched {target}",
        "released": f"the {target} is released in the {destination}",
    }
    add_choice(
        "multi_view_phase_consistency",
        [pair_grasp, pair_grasp],
        "Which action phase explains both synchronized views?",
        [
            f"holding the {target} between the fingers",
            f"approaching the untouched {target}",
            f"establishing contact with the {target}",
            f"the {target} is released in the {destination}",
            "idle with no object interaction",
        ],
        phase_text[phase(states[pair_grasp])],
        {
            "operator": "simulator_phase_classifier",
            "frame": pair_grasp,
            "phase": phase(states[pair_grasp]),
        },
        [view, other],
    )
    contexts = []
    for index in ir["sampled_indices"]:
        try:
            short_trajectory(states, index, view)
        except ValueError:
            continue
        contexts.append(index)
    if len(contexts) < 2:
        raise ValueError("Need two supported trajectory contexts at 20 Hz")
    for family, context in zip(
        [
            "continuous_trajectory_eval_format/sharerobot_trajectory_variable_point_format",
            "continuous_trajectory_eval_format/vabench_visual_trace_8point_format",
        ],
        contexts[:2],
    ):
        n = 8
        traj, offsets = short_trajectory(states, context, view)
        spec = {
            "type": "traj2d",
            "traj": traj,
            "tol": 40.0,
            "key": "point_2d",
            "n_points": n,
            "gt_motion": sum(math.dist(a, b) for a, b in zip(traj, traj[1:])),
            "strict_schema": {
                "kind": "point_trajectory",
                "point_key": "point_2d",
                "length": n,
                "coordinate_dim": 2,
                "coordinate_min": 0,
                "coordinate_max": 1000,
                "allow_extra_keys": False,
            },
        }
        add_record(
            family,
            [frame_image(context, view)],
            trajectory_question(instruction, states[context]["eef_2d"][view]),
            spec,
            {
                "operator": "calibrated_eef_projection",
                "context_frame": context,
                "state_indices": list(range(context + 1, context + 11)),
                "waypoint_frame_offsets": offsets,
                "horizon_frames": 10,
                "rate_hz": 20,
                "exclude_current": True,
                "view": view,
            },
        )
    names = {record["metadata"]["family"] for record in rows}
    if names != set(FAMILIES) or len(rows) != 40:
        raise ValueError(
            f"Coverage error: missing {set(FAMILIES) - names}, extra {names - set(FAMILIES)}"
        )
    task_path = write_targets(root, rows, "robocasa_vqa_targets.json")
    rows = render_file(task_path)
    for record in rows:
        if record["messages"][0]["content"].count("<image>") != len(record["images"]):
            raise ValueError("Image marker mismatch")
        if not all((root / p).is_file() for p in record["images"]):
            raise FileNotFoundError(record["id"])
    rows.sort(key=lambda record: FAMILIES.index(record["metadata"]["family"]))
    write_gallery(root, rows)
    (root / "robocasa_39_vqa.json").write_text(json.dumps(rows, indent=2) + "\n")
    manifest = {
        "episode": ir["episode_id"],
        "family_count": 39,
        "record_count": len(rows),
        "families": FAMILIES,
        "input": "ir/episode_ir.json",
        "resolution": ir["resolution"],
        "operators": ir["operators"],
        "interface_note": "Point-output families use normalized coordinates. Planning follows pick-and-place task roles; grasp and placement use physical contacts.",
    }
    (root / "ir/robocasa_39_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(
        "Built 39 RoboCasa families from raw episode IR:", root / "robocasa_39_vqa.json"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compile_episode(args.output.resolve())
