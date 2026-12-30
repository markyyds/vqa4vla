"""Check IR rendering and export provenance enforcement."""

import json
import tempfile
import unittest
from pathlib import Path

from vqa4vla.task_ir import render_file, render_target, target_item, write_targets
from vqa4vla.training.export_rl_dataset import checked_target


class TaskIRTests(unittest.TestCase):
    def test_target_controls_answer(self):
        item = target_item(
            "test",
            [],
            "Choose",
            {"type": "choice", "labels": ["A", "B"], "correct_label": "A"},
            {"generation": {"generator": "scripted"}},
        )
        self.assertEqual(render_target(item)["answer"], "A")
        item["target"]["correct_label"] = "B"
        self.assertEqual(render_target(item)["answer"], "B")
        item["answer"] = "A"
        with self.assertRaises(ValueError):
            render_target(item)

    def test_export_requires_untampered_ir(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            item = target_item(
                "test",
                [],
                "Choose",
                {"type": "choice", "labels": ["A", "B"], "correct_label": "B"},
                {"generation": {"generator": "scripted"}},
            )
            path = write_targets(root, [item], "targets.json")
            row = render_file(path)[0]
            self.assertEqual(checked_target(row, root), item)
            row["answer"] = "A"
            with self.assertRaises(ValueError):
                checked_target(row, root)
            row = render_file(path)[0]
            path.write_text(json.dumps({"items": []}))
            with self.assertRaises(ValueError):
                checked_target(row, root)
            del row["metadata"]["task_ir"]
            with self.assertRaises(ValueError):
                checked_target(row, root)
