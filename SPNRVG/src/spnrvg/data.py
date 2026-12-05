"""Source-disjoint reviewed clips with the historical sampling convention."""

import math
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .io import read_jsonl, safe_path


def source_index(path, split):
    rows = read_jsonl(path)
    result = {}
    for r in rows:
        if r.get("split") != split or r.get("source") in result:
            raise ValueError(f"Wrong split or duplicate source in {path}")
        if not all(isinstance(r.get(k), str) and r[k] for k in ("source", "path", "category")):
            raise ValueError(f"Missing source/path/category in {path}")
        safe_path(Path.cwd(), r["path"])
        result[r["source"]] = r
    return result


def indices_for(start, fps, frames=16, target_fps=8):
    if not math.isfinite(start) or start < 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid start time or source frame rate")
    return [round((start + j / target_fps) * fps) for j in range(frames)]


class Clips(Dataset):
    """verified=true means caption review; it does NOT imply an anomaly label."""

    def __init__(self, manifest, clips, root, split="train", frames=16, fps=8, height=320, width=512):
        if split not in ("train", "val"):
            raise ValueError("Test videos cannot be used for adapter training/validation")
        self.sources = source_index(manifest, split)
        self.rows = read_jsonl(clips)
        self.root = Path(root)
        self.frames, self.fps, self.height, self.width = frames, fps, height, width
        keys = set()
        for r in self.rows:
            if r.get("source") not in self.sources or r.get("verified") is not True:
                raise ValueError("Clip must be caption-reviewed and belong to the requested split")
            if r.get("split", split) != split or r.get("usable", True) is not True:
                raise ValueError("Wrong split or rejected clip")
            if not isinstance(r.get("prompt"), str) or not r["prompt"].strip():
                raise ValueError("A nonempty prompt is required")
            start = r.get("start_seconds")
            if not isinstance(start, (int, float)) or not math.isfinite(start) or start < 0:
                raise ValueError("A finite nonnegative start_seconds is required")
            if (
                r.get("category", self.sources[r["source"]]["category"])
                != self.sources[r["source"]]["category"]
            ):
                raise ValueError("Clip/source category mismatch")
            key = r["source"], start
            if key in keys:
                raise ValueError("Duplicate clip")
            keys.add(key)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        from decord import VideoReader, cpu

        row = self.rows[i]
        path = safe_path(self.root, self.sources[row["source"]]["path"])
        reader = VideoReader(str(path), ctx=cpu(0), width=self.width, height=self.height, num_threads=1)
        idx = indices_for(row["start_seconds"], reader.get_avg_fps(), self.frames, self.fps)
        if max(idx) >= len(reader):
            raise ValueError(f"Clip exceeds source duration: {path}")
        x = torch.from_numpy(reader.get_batch(idx).asnumpy()).permute(3, 0, 1, 2).float()
        return x / 127.5 - 1, row["prompt"]


def datasets(config, check_files=False):
    p, v = config["paths"], config["video"]
    train = Clips(p["train_manifest"], p["train_clips"], p["data_root"], "train", **v)
    val = Clips(p["val_manifest"], p["val_clips"], p["data_root"], "val", **v)
    test = source_index(p["test_manifest"], "test")
    partitions = [train.sources, val.sources, test]
    for i, partition in enumerate(partitions):
        for other in partitions[i + 1 :]:
            if set(partition) & set(other):
                raise ValueError("Source leakage between train/validation/test manifests")
            if {r["path"] for r in partition.values()} & {r["path"] for r in other.values()}:
                raise ValueError("Source path leakage between partitions")
    if check_files:
        for dataset in (train, val):
            for row in dataset.rows:
                path = safe_path(dataset.root, dataset.sources[row["source"]]["path"])
                if not path.is_file():
                    raise FileNotFoundError(path)
    return train, val
