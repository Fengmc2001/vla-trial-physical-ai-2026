"""Exercise the real recording and check that the verifier catches mismatched evidence."""
import json
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
import unittest

from scripts.verify_demo import RUN, verify


class RecordingTests(unittest.TestCase):
    def test_published_measurements_and_transient_disturbance(self):
        result = verify()
        self.assertEqual((result["samples"], result["actions"]), (1202, 5))
        self.assertEqual(len(result["checks"]), 7)
        self.assertTrue(all(result["checks"].values()))
        self.assertEqual(result["transport_samples"], 389)
        self.assertAlmostEqual(result["max_offset_mm"], 0.266, places=3)
        self.assertAlmostEqual(result["push_mm"], 175.989, places=3)
        self.assertLess(result["max_red_mm"], 0.001)
        self.assertEqual(result["negative_control"], "protected_object_moved")

    def test_mismatched_inputs_and_scores_fail(self):
        for filename, key, value, message in [
            ("inference/model-output.json", "image_sha256", "0" * 64, "camera frame"),
            ("executed-plan.json", "plan", {}, "executed plan"),
            ("evaluation.json", "sample_count", 1, "sample_count"),
            ("final.json", "object_positions", {}, "Final positions"),
        ]:
            with self.subTest(filename=filename), TemporaryDirectory() as tmp:
                root = Path(tmp)
                for item in [*RUN.glob("*.json"), *RUN.glob("inference/*.json"), RUN / "initial.png"]:
                    dest = root / item.relative_to(RUN)
                    dest.parent.mkdir(exist_ok=True)
                    copy2(item, dest)
                data = json.loads((root / filename).read_text(encoding="utf-8"))
                data[key] = value
                (root / filename).write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    verify(root)
