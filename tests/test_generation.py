"""Check that semantic answers follow model responses and never default."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from vqa4vla.droid.compile_droid_29 import model_choice
from vqa4vla.semantic_labels import SemanticAnnotator
from vqa4vla.task_ir import render_target


class GenerationTests(unittest.TestCase):
    def annotate(self, answer, supported=True):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        image = root / "frame.jpg"
        Image.new("RGB", (16, 16), "white").save(image)
        annotation = {
            "answer": answer,
            "supported": supported,
            "evidence": "Visible object and gripper relation.",
        }
        payload = {"choices": [{"message": {"content": json.dumps(annotation)}}]}
        client = SemanticAnnotator(root, "test-model", "http://localhost:8000/v1")
        with patch(
            "urllib.request.urlopen",
            return_value=io.BytesIO(json.dumps(payload).encode()),
        ) as request:
            result = client.choose(
                "test_family", [image], "Is the object held?", ["No", "Yes"]
            )
            self.assertEqual(request.call_count, 1)
        return result, root

    def test_response_changes_target(self):
        self.assertEqual(self.annotate("A")[0][0], "No")
        self.assertEqual(self.annotate("B")[0][0], "Yes")

    def test_compiler_uses_model_label(self):
        for label in ("A", "B"):
            (_, evidence), root = self.annotate(label)
            client = SemanticAnnotator(root, "test-model", "http://localhost:8000/v1")
            rows = []
            model_choice(
                rows,
                "demo_episode",
                "test_family",
                [root / "frame.jpg"],
                "Is the object held?",
                ["No", "Yes"],
                root,
                client,
            )
            self.assertNotIn("answer", rows[0])
            self.assertEqual(render_target(rows[0])["answer"], label)
            self.assertEqual(rows[0]["metadata"]["generation"], evidence)

    def test_unsupported_label_has_no_default(self):
        with self.assertRaises(ValueError):
            self.annotate("A", supported=False)
        with self.assertRaises(ValueError):
            self.annotate("Z")

    def test_trace_retains_actual_response(self):
        (_, evidence), root = self.annotate("B")
        trace = json.loads((root / evidence["annotation_file"]).read_text())
        self.assertEqual(json.loads(trace["response"]), trace["annotation"])
        self.assertEqual(trace["annotation"]["answer"], "B")
        self.assertEqual(len(trace["image_sha256"]), 1)


if __name__ == "__main__":
    unittest.main()
