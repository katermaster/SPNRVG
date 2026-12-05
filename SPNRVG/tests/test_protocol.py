import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from spnrvg.config import load_config
from spnrvg.data import Clips, datasets, indices_for
from spnrvg.evaluate import paired_summary
from spnrvg.io import safe_path, write_jsonl
from spnrvg.metrics import evaluate_fvd, frechet_distance, spectral_changes
from spnrvg.train import resume_options

ROOT = Path(__file__).resolve().parents[1]


class ProtocolTests(unittest.TestCase):
    def test_released_splits_and_ablation_settings(self):
        config = load_config(ROOT / "configs/full.yaml")
        for key, value in config["paths"].items():
            config["paths"][key] = str(ROOT / value)
        train, val = datasets(config)
        self.assertEqual((len(train), len(val)), (138, 25))
        self.assertEqual(len({r["category"] for r in val.rows}), 13)
        self.assertNotIn("Abuse", {r["category"] for r in val.rows})
        no_spec = load_config(ROOT / "configs/no_spectral.yaml")
        self.assertEqual(no_spec["train"]["lambda_spec"], 0)
        self.assertEqual(no_spec["train"]["lambda_temp"], 0.1)

    def test_strict_config_and_cycle(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            p = Path(tmp) / "bad.yaml"
            for content in ("train:\n  update: 5\n", "extends: bad.yaml\n", "video:\n  frames: 64\n"):
                p.write_text(content)
                with self.assertRaises(ValueError):
                    load_config(p)

    def test_path_and_data_guards(self):
        for path in ("../secret", "C:/secret", "x\\y"):
            with self.assertRaises(ValueError):
                safe_path(ROOT, path)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp)
            write_jsonl(
                root / "sources.jsonl", [{"source": "a", "path": "a.mp4", "category": "A", "split": "train"}]
            )
            clip = {"source": "a", "start_seconds": 0, "prompt": "scene", "verified": False}
            write_jsonl(root / "clips.jsonl", [clip])
            with self.assertRaises(ValueError):
                Clips(root / "sources.jsonl", root / "clips.jsonl", root)
            clip["verified"] = True
            write_jsonl(root / "clips.jsonl", [clip, clip])
            with self.assertRaises(ValueError):
                Clips(root / "sources.jsonl", root / "clips.jsonl", root)
        self.assertEqual(indices_for(0, 24, 3, 8), [0, 3, 6])

    def test_frechet_analytic_cases(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(20, 4))
        self.assertAlmostEqual(frechet_distance(x, x), 0, places=10)
        self.assertAlmostEqual(frechet_distance(x, x + 2), 16, places=10)
        self.assertAlmostEqual(frechet_distance(x, -x), frechet_distance(-x, x), places=10)
        with self.assertRaises(ValueError):
            frechet_distance(x[:1], x)

    def test_fvd_rejects_mismatched_extractors(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            p, q = Path(tmp) / "a.npz", Path(tmp) / "b.npz"
            np.savez(p, features=np.ones((4, 2)), protocol=json.dumps({"weights": "a"}))
            np.savez(q, features=np.ones((4, 2)), protocol=json.dumps({"weights": "b"}))
            with self.assertRaises(ValueError):
                evaluate_fvd(p, q, Path(tmp) / "result.json")

    def test_static_spectrum_and_prompt_cluster_statistics(self):
        frame = np.random.default_rng(1).integers(0, 256, (8, 8, 3), dtype=np.uint8)
        self.assertTrue(np.all(spectral_changes(np.repeat(frame[None], 4, axis=0)) == 0))
        rows = {f"p{p}s{s}": {"id": f"p{p}"} for p in range(3) for s in range(2)}
        base = {k: 0.4 for k in rows}
        result = paired_summary({"base": base, "full": {k: 0.6 for k in rows}}, rows, "base")
        self.assertAlmostEqual(result["full"]["paired_delta_vs_baseline"], 0.2)
        np.testing.assert_allclose(result["full"]["prompt_cluster_bootstrap_95ci"], [0.2, 0.2])
        with self.assertRaises(ValueError):
            paired_summary({"base": base, "full": {}}, rows, "base")

    def test_resume_change_detection(self):
        a = load_config(ROOT / "configs/full.yaml")
        b = load_config(ROOT / "configs/full.yaml")
        b["train"]["updates"] = 600
        b["paths"]["output"] = "runs/relocated"
        self.assertEqual(resume_options(a), resume_options(b))
        b["train"]["lambda_temp"] = 0
        self.assertNotEqual(resume_options(a), resume_options(b))


if __name__ == "__main__":
    unittest.main()
