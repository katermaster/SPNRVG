"""File-level metric tests use synthetic fixtures, not scientific result data."""

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from spnrvg.evaluate import run as evaluate
from spnrvg.io import sha256, write_json, write_jsonl
from spnrvg.metrics import (
    detection_metrics,
    evaluate_fvd,
    extract_i3d,
    generated_index,
    spectral_drift,
)

ROOT = Path(__file__).resolve().parents[1]


class ToyFeatureExtractor(torch.nn.Module):
    """Exercise the TorchScript API without impersonating an I3D model."""

    def forward(self, x, rescale: bool = True, resize: bool = True, return_features: bool = True):
        if not rescale or not resize or not return_features:
            raise ValueError("Unexpected extractor flags")
        return torch.cat((x.mean((2, 3, 4)), x.std((2, 3, 4))), dim=1)


class EvaluationIOTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir=ROOT)
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def fixture(self, variant):
        folder = self.root / variant
        folder.mkdir()
        video = {"frames": 16, "fps": 8, "height": 32, "width": 32}
        prompt = {"id": "scene", "category": "A", "prompt": "A street scene."}
        protocol = {
            "video": video,
            "prompts": [prompt],
            "seeds": [10],
            "seed_rule": "seed_base + prompt_index",
            "sample": {"steps": 50, "eta": 0.0, "guidance": 7.5, "precision": "bf16"},
            "checkpoint_sha256": "fixture",
            "backbone_config_sha256": "fixture",
            "backbone_code": {},
            "code": {},
            "environment": {},
        }
        write_json(folder / "protocol.json", protocol)
        # Pair preparation verifies provenance, not decoding; media tests are below.
        content = folder / "scene__seed10.mp4"
        content.write_bytes(b"synthetic pair preparation fixture")
        record = {
            **prompt,
            "pair": "scene__seed10",
            "path": content.name,
            "seed_base": 10,
            "seed": 10,
            "video": video,
            "sha256": sha256(content),
        }
        write_json(folder / "scene__seed10.json", record)
        return folder, protocol, record

    def test_index_rejects_changed_video_or_prompt(self):
        folder, _, record = self.fixture("base")
        self.assertEqual(len(generated_index(folder)), 1)
        changed = copy.deepcopy(record)
        changed["prompt"] = "A different scene."
        write_json(folder / "scene__seed10.json", changed)
        with self.assertRaisesRegex(ValueError, "protocol"):
            generated_index(folder)
        write_json(folder / "scene__seed10.json", record)
        (folder / record["path"]).write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "hash"):
            generated_index(folder)

    def test_paired_preparation_rejects_sampler_change(self):
        self.fixture("base")
        folder, protocol, _ = self.fixture("full")
        repo = self.root / "external"
        (repo / "vbench").mkdir(parents=True)
        (repo / "vbench/utils.py").write_text("# No VBench execution in this test.\n")
        evaluate(self.root, repo, self.root / "prepared", ["base", "full"], prepare_only=True)
        self.assertTrue((self.root / "prepared/inputs.json").is_file())
        protocol["sample"]["guidance"] = 8.0
        write_json(folder / "protocol.json", protocol)
        with self.assertRaisesRegex(ValueError, "Sampler mismatch"):
            evaluate(self.root, repo, self.root / "bad", ["base", "full"], prepare_only=True)

    def write_media_manifest(self):
        import cv2

        records = []
        for index in range(2):
            path = self.root / f"fixture-{index}.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 8.0, (32, 32))
            self.assertTrue(writer.isOpened(), "MJPG test video writer unavailable")
            try:
                for t in range(16):
                    frame = np.full((32, 32, 3), 35 + index * 90, dtype=np.uint8)
                    frame[8:16, t : t + 8] = [220, 90, 20]
                    writer.write(frame)
            finally:
                writer.release()
            records.append({"id": f"clip{index}", "category": "A", "path": path.name, "sha256": sha256(path)})
        manifest = self.root / "videos.jsonl"
        write_jsonl(manifest, records)
        return manifest, records

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "Optional OpenCV is not installed")
    def test_video_spectral_roundtrip_and_category_guard(self):
        manifest, records = self.write_media_manifest()
        result = spectral_drift(manifest, manifest, self.root / "spectral.json")
        self.assertAlmostEqual(result["spectral_drift"], 0.0)
        self.assertEqual(result["transition_counts"], [{"A": 30}, {"A": 30}])
        records[0]["category"] = "B"
        write_jsonl(self.root / "different.jsonl", records)
        with self.assertRaisesRegex(ValueError, "category sets"):
            spectral_drift(manifest, self.root / "different.jsonl", self.root / "invalid.json")

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "Optional OpenCV is not installed")
    def test_feature_archive_to_distance_roundtrip(self):
        manifest, _ = self.write_media_manifest()
        weights = self.root / "toy-extractor.pt"
        torch.jit.script(ToyFeatureExtractor()).save(str(weights))
        features = self.root / "features.npz"
        extract_i3d(manifest, weights, features, device="cpu")
        with np.load(features, allow_pickle=False) as archive:
            self.assertEqual(archive["features"].shape, (2, 6))
            self.assertEqual(json.loads(archive["protocol"].item())["weights_sha256"], sha256(weights))
        result = evaluate_fvd(features, features, self.root / "distance.json")
        self.assertAlmostEqual(result["fvd"], 0.0, places=6)

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "Optional scikit-learn is not installed")
    def test_detection_scores_and_alignment_guard(self):
        predictions = self.root / "predictions.npz"
        np.savez(predictions, labels=[0, 1, 0, 1], scores=[0.1, 0.9, 0.2, 0.8])
        result = detection_metrics(predictions, self.root / "scores.json")
        self.assertEqual(result["auc_percent"], 100.0)
        self.assertEqual(result["ap_percent"], 100.0)
        np.savez(predictions, labels=[0, 1], scores=[0.1, 0.9, 0.2])
        with self.assertRaises(ValueError):
            detection_metrics(predictions, self.root / "invalid.json")


if __name__ == "__main__":
    unittest.main()
