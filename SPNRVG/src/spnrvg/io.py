"""Portable manifests, atomic artifacts, and content-based provenance."""

import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("Expected an object")
                    rows.append(row)
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"{path}:{number}: invalid JSON object") from exc
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows), encoding="utf-8"
    )
    os.replace(temporary, path)


def safe_path(root, relative):
    """Resolve a portable relative path without allowing root escape."""
    relative = str(relative)
    if "\\" in relative or ":" in relative or Path(relative).is_absolute():
        raise ValueError(f"Expected a portable relative path: {relative}")
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path escapes root: {relative}")
    return path


def tree_hashes(root):
    root = Path(root)
    return {
        p.relative_to(root).as_posix(): sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and p.suffix in {".py", ".yaml", ".yml", ".json"}
        and ".git" not in p.parts
        and "__pycache__" not in p.parts
    }


def environment():
    import torch

    versions = {}
    for name in (
        "torch",
        "torchvision",
        "numpy",
        "scipy",
        "decord",
        "pytorch-lightning",
        "open-clip-torch",
        "transformers",
        "omegaconf",
        "imageio",
        "lpips",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
        "installed_distributions": dict(
            sorted(
                (d.metadata["Name"], d.version)
                for d in importlib.metadata.distributions()
                if d.metadata.get("Name")
            )
        ),
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
