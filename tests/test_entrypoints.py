"""Exercise the source checkout without downloads or model services."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from vqa4vla.robocasa.compile_robocasa_39 import write_gallery
from vqa4vla.task_ir import render_file, target_item, write_targets

ROOT = Path(__file__).resolve().parents[1]


class EntrypointTests(unittest.TestCase):
    def test_gallery_template(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_gallery(root, [])
            template = ROOT / "examples/templates/episode_gallery.html"
            self.assertEqual(
                (root / "index.html").read_text(),
                template.read_text().replace("{{cards}}", ""),
            )

    def test_dataset_scripts_outside_repo(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = []
            for source, color, label in (
                ("droid", "red", "A"),
                ("robocasa", "blue", "B"),
            ):
                name = f"{source}.png"
                Image.new("RGB", (16, 16), color).save(root / name)
                items.append(
                    target_item(
                        source,
                        [name],
                        "Which color? (A) red (B) blue. Answer with the option label.",
                        {
                            "type": "choice",
                            "labels": ["A", "B"],
                            "correct_label": label,
                        },
                        {
                            "source_dataset": source,
                            "family": "color",
                            "generation": {"generator": "scripted"},
                        },
                    )
                )
            rows = render_file(write_targets(root, items, "targets.json"))
            (root / "input.json").write_text(json.dumps(rows))
            for script, args in (
                ("export_rl_dataset.py", ["--input", "input.json", "--output", "out"]),
                ("verify_rl_dataset.py", ["--dataset", "out/rl_vqa.json"]),
            ):
                subprocess.run(
                    [sys.executable, ROOT / "scripts" / script, *args],
                    cwd=root,
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
            exported = json.loads((root / "out/rl_vqa.json").read_text())
            self.assertEqual(
                {row["data_source"]: row["answer"] for row in exported},
                {"droid": "A", "robocasa": "B"},
            )
