import hashlib
import unittest

import numpy as np
from infer import CONFIG, ROOT, predict, session
from PIL import Image


class RuntimeTest(unittest.TestCase):
    def test_artifacts(self):
        paths = set()
        for row in (ROOT / "SHA256SUMS").read_text().splitlines():
            digest, path = row.split()
            self.assertEqual(
                hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), digest
            )
            paths.add(path)
        self.assertEqual(paths, set(CONFIG["variants"].values()))

    def test_inference(self):
        for variant in CONFIG["variants"]:
            runtime = session(variant)
            out = predict(runtime, Image.new("RGB", (173, 89), "gray"))
            kind = CONFIG["kind"]
            if kind == "mask":
                self.assertEqual(out.shape, (352, 256))
                self.assertTrue(np.all((out >= 0) & (out <= 1)))
            elif kind == "ctc":
                self.assertIsInstance(out, str)
                self.assertEqual(
                    len(CONFIG["labels"]), runtime.get_outputs()[0].shape[-1]
                )
            elif kind == "scene":
                self.assertEqual(set(out), set(CONFIG["labels"]))
            elif kind == "class":
                self.assertIn(out, CONFIG["labels"])
            else:
                self.assertIsInstance(out, list)
