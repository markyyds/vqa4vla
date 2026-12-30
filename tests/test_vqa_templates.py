"""Test temporal sampling and VQA output schemas."""

import unittest

from vqa4vla.geometry import point_spec
from vqa4vla.task_ir import render_target, target_item
from vqa4vla.vqa_templates import POINT_OUTPUT, short_trajectory, verify_template


class VQATemplateTests(unittest.TestCase):
    def test_future_window_excludes_current_and_later_frames(self):
        states = [
            {"time": i / 20, "eef_2d": {"camera": [i * 10, i * 5]}} for i in range(20)
        ]
        points, offsets = short_trajectory(states, 2, "camera")
        self.assertEqual(len(points), 8)
        self.assertEqual(points[0], [30, 15])
        self.assertEqual(points[-1], [120, 60])
        self.assertEqual(offsets[0], 1)
        self.assertEqual(offsets[-1], 10)
        states[13]["eef_2d"]["camera"] = [999, 999]
        self.assertEqual(short_trajectory(states, 2, "camera")[0], points)
        states[3]["time"] += 0.01
        with self.assertRaises(ValueError):
            short_trajectory(states, 2, "camera")

    def test_short_clip_cannot_claim_ten_future_frames(self):
        states = [{"time": i / 20, "eef_2d": {"camera": [i, i]}} for i in range(10)]
        with self.assertRaises(ValueError):
            short_trajectory(states, 0, "camera")

    def test_point_prompt_requires_declared_schema(self):
        item = target_item(
            "test",
            [],
            "Point to the object. " + POINT_OUTPUT,
            point_spec([20, 30]),
            {"source_dataset": "RoboCasa", "generation": {"generator": "scripted"}},
        )
        row = render_target(item)
        verify_template(row)
        row["messages"][0]["content"] = row["messages"][0]["content"].replace(
            POINT_OUTPUT, "Return a bounding box."
        )
        with self.assertRaises(ValueError):
            verify_template(row)
