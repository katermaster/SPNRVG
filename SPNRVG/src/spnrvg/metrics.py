"""Explicit metric contracts; no invented composite temporal score."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .io import environment, read_jsonl, safe_path, sha256, write_json, write_jsonl
from .losses import amplitude


def decode_video(path):
    """Read all frames as uint8 T,H,W,RGB; never silently resample or resize."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    frames = []
    fps = cap.get(cv2.CAP_PROP_FPS)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames or not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Empty or invalid video: {path}")
    return np.stack(frames), fps


def generated_index(folder):
    root = Path(folder)
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    expected = {
        f"{r['id']}__seed{s}": {
            "id": r["id"],
            "prompt": r["prompt"],
            "category": r["category"],
            "seed_base": s,
            "seed": s + i,
            "video": protocol["video"],
        }
        for s in protocol["seeds"]
        for i, r in enumerate(protocol["prompts"])
    }
    result = []
    for pair in sorted(expected):
        record = json.loads((root / f"{pair}.json").read_text(encoding="utf-8"))
        video = safe_path(root, record["path"])
        if record["pair"] != pair or sha256(video) != record["sha256"]:
            raise ValueError(f"Output metadata/hash mismatch: {pair}")
        if any(record.get(k) != v for k, v in expected[pair].items()):
            raise ValueError(f"Output does not match its generation protocol: {pair}")
        result.append(record)
    return result


def index_generated(folder, output):
    output = Path(output)
    folder = Path(folder).resolve()
    # Paths are relative to this manifest, not to a former server directory.
    import os

    rows = [
        {**r, "path": Path(os.path.relpath(folder / r["path"], output.parent)).as_posix()}
        for r in generated_index(folder)
    ]
    write_jsonl(output, rows)


def video_records(manifest):
    path = Path(manifest).resolve()
    rows = read_jsonl(path)
    seen = set()
    result = []
    for row in rows:
        if not isinstance(row.get("id"), str) or not row.get("category"):
            raise ValueError("Video records require id and category")
        key = row.get("pair", row["id"])
        if key in seen:
            raise ValueError("Duplicate video ID/pair")
        seen.add(key)
        # A local manifest can explicitly reference ../; do not accept remote URLs.
        if "://" in str(row.get("path", "")):
            raise ValueError("Expected a local video path")
        video = (path.parent / row["path"]).resolve()
        if row.get("sha256") and sha256(video) != row["sha256"]:
            raise ValueError(f"Video changed: {video}")
        result.append({**row, "resolved": str(video), "sha256": sha256(video)})
    return result


def spectral_changes(frames):
    """Eq. (13): sum bins, average RGB channels, retain each adjacent transition."""
    if frames.ndim != 4 or frames.shape[-1] != 3 or len(frames) < 2:
        raise ValueError("Expected at least two RGB frames")
    x = torch.from_numpy(np.ascontiguousarray(frames)).float().permute(0, 3, 1, 2) / 127.5 - 1
    spectrum = amplitude(x)
    return spectrum.diff(dim=0).abs().sum((-2, -1)).mean(1).numpy()


def spectral_drift(real_manifest, generated_manifest, output):
    from scipy.stats import wasserstein_distance

    populations, audit, shapes = [], [], set()
    for manifest in (real_manifest, generated_manifest):
        classes = defaultdict(list)
        records = video_records(manifest)
        for row in records:
            frames, fps = decode_video(row["resolved"])
            shapes.add((frames.shape, round(fps, 5)))
            classes[row["category"]].extend(spectral_changes(frames).tolist())
        populations.append(classes)
        audit.append(records)
    if len(shapes) != 1:
        raise ValueError("Spectral comparison requires matching frame count, fps, and resolution")
    if set(populations[0]) != set(populations[1]):
        raise ValueError("Real/generated category sets differ; do not silently omit missing categories")
    scores = {
        k: float(wasserstein_distance(populations[0][k], populations[1][k])) for k in sorted(populations[0])
    }
    result = {
        "spectral_drift": float(np.mean(list(scores.values()))),
        "per_category": scores,
        "protocol": "RGB[-1,1]; spatial orthonormal FFT; amplitude normalized per channel/frame; adjacent L1; macro category W1",
        "transition_counts": [{k: len(v) for k, v in p.items()} for p in populations],
        "inputs": audit,
        "environment": environment(),
    }
    write_json(output, result)
    return result


def frechet_distance(x, y):
    """Unbiased sample covariance and symmetric PSD square root in float64."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or min(len(x), len(y)) < 2:
        raise ValueError("Need two finite N,D feature matrices, with N>=2 and matching D")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite features")
    a, b = np.atleast_2d(np.cov(x, rowvar=False)), np.atleast_2d(np.cov(y, rowvar=False))
    eig, vec = np.linalg.eigh((a + a.T) / 2)
    sqrt_a = (vec * np.sqrt(np.maximum(eig, 0))) @ vec.T
    middle = sqrt_a @ b @ sqrt_a
    root_trace = np.sqrt(np.maximum(np.linalg.eigvalsh((middle + middle.T) / 2), 0)).sum()
    value = np.square(x.mean(0) - y.mean(0)).sum() + np.trace(a) + np.trace(b) - 2 * root_trace
    return float(max(value, 0))


def extract_i3d(manifest, weights, output, device="cuda"):
    """StyleGAN-V TorchScript I3D contract; trusted local checkpoint required."""
    records = video_records(manifest)
    detector = torch.jit.load(str(weights), map_location=device).eval().float()
    values, shapes = [], set()
    with torch.no_grad():
        for row in records:
            frames, fps = decode_video(row["resolved"])
            if len(frames) != 16:
                raise ValueError("This release fixes the FVD protocol to 16-frame clips")
            shapes.add((frames.shape, round(fps, 5)))
            x = torch.from_numpy(frames.copy()).permute(3, 0, 1, 2)[None].float().to(device)
            features = detector(x, rescale=True, resize=True, return_features=True)
            if features.ndim != 2 or features.shape[0] != 1:
                raise ValueError("I3D must return B,D pre-softmax features")
            values.append(features.cpu().numpy())
    if len(shapes) != 1:
        raise ValueError("Mixed video formats in I3D input")
    meta = {
        "extractor": "StyleGAN-V-compatible I3D TorchScript",
        "weights_sha256": sha256(weights),
        "input": "B,C,T,H,W RGB float32 [0,255]",
        "flags": {"rescale": True, "resize": True, "return_features": True},
        "video_shape_and_fps": list(shapes)[0],
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        np.savez_compressed(handle, features=np.concatenate(values), protocol=json.dumps(meta))
    write_json(
        output.with_suffix(".json"), {"protocol": meta, "inputs": records, "environment": environment()}
    )


def evaluate_fvd(real, generated, output):
    with np.load(real, allow_pickle=False) as a, np.load(generated, allow_pickle=False) as b:
        if json.loads(a["protocol"].item()) != json.loads(b["protocol"].item()):
            raise ValueError("I3D extraction protocols/checkpoints differ")
        result = {
            "fvd": frechet_distance(a["features"], b["features"]),
            "real_count": len(a["features"]),
            "generated_count": len(b["features"]),
            "feature_dimension": a["features"].shape[1],
            "protocol": json.loads(a["protocol"].item()),
            "inputs_sha256": [sha256(real), sha256(generated)],
        }
    write_json(output, result)
    return result


def paired_metrics(pairs, output, device="cpu"):
    """Reference-based reconstruction metrics, never arbitrary text-video pairing."""
    import lpips
    from skimage.metrics import structural_similarity

    rows = read_jsonl(pairs)
    root = Path(pairs).resolve().parent
    model = lpips.LPIPS(net="alex", version="0.1").to(device).eval()
    model_hash = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        model_hash.update(name.encode("utf-8"))
        model_hash.update(str((tensor.dtype, tuple(tensor.shape))).encode("utf-8"))
        model_hash.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    scores, seen = [], set()
    with torch.no_grad():
        for r in rows:
            if r.get("aligned") is not True or not r.get("alignment_basis"):
                raise ValueError("Each pair needs aligned=true and a documented alignment_basis")
            if not r.get("id") or r["id"] in seen:
                raise ValueError("Pair IDs must be unique")
            seen.add(r["id"])
            ref, pred = root / r["reference"], root / r["prediction"]
            x, fx = decode_video(ref)
            y, fy = decode_video(pred)
            if x.shape != y.shape or abs(fx - fy) > 1e-5:
                raise ValueError("Aligned pairs must have identical frame counts, shape, and fps")
            ssim = [
                structural_similarity(
                    a / 255.0,
                    b / 255.0,
                    channel_axis=-1,
                    data_range=1.0,
                    gaussian_weights=True,
                    sigma=1.5,
                    use_sample_covariance=False,
                )
                for a, b in zip(x, y)
            ]
            a, b = [
                torch.from_numpy(z.copy()).permute(0, 3, 1, 2).float().to(device) / 127.5 - 1 for z in (x, y)
            ]
            distances = [model(a[i : i + 1], b[i : i + 1]).item() for i in range(len(a))]
            scores.append(
                {
                    **r,
                    "ssim": float(np.mean(ssim)),
                    "lpips": float(np.mean(distances)),
                    "reference_sha256": sha256(ref),
                    "prediction_sha256": sha256(pred),
                }
            )
    result = {
        "ssim": float(np.mean([r["ssim"] for r in scores])),
        "lpips": float(np.mean([r["lpips"] for r in scores])),
        "per_video": scores,
        "aggregation": "equal video mean of per-video frame means",
        "environment": environment(),
        "lpips_state_sha256": model_hash.hexdigest(),
        "protocol": "LPIPS AlexNet v0.1 RGB[-1,1]; SSIM RGB[0,1], Gaussian sigma1.5, population covariance",
    }
    write_json(output, result)
    return result


def detection_metrics(predictions, output):
    """Compute frame-level AUC/AP from aligned scores, not synthetic class labels."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    with np.load(predictions, allow_pickle=False) as file:
        labels, scores = file["labels"], file["scores"]
        if labels.ndim != 1 or labels.shape != scores.shape or not np.isfinite(scores).all():
            raise ValueError("Need equal-length finite frame score and label vectors")
        if set(np.unique(labels)) != {0, 1}:
            raise ValueError("Both normal=0 and anomalous=1 ground-truth frames are required")
        result = {
            "auc_percent": 100 * float(roc_auc_score(labels, scores)),
            "ap_percent": 100 * float(average_precision_score(labels, scores)),
            "frames": len(labels),
            "input_sha256": sha256(predictions),
            "scope": "Evaluation of provided aligned frame predictions; not RTFM training reproduction",
        }
    write_json(output, result)
    return result
