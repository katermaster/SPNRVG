"""Official VBench dimensions with matched prompts/seeds and cluster intervals."""

import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from .io import environment, sha256, tree_hashes, write_json
from .metrics import generated_index

DIMENSIONS = ("subject_consistency", "motion_smoothness", "dynamic_degree")


def paired_summary(scores, rows, baseline, repeats=2000, seed=42):
    """Bootstrap prompt clusters after averaging paired differences over seeds."""
    if baseline not in scores:
        raise ValueError("Missing baseline")
    keys = sorted(scores[baseline])
    if not keys or any(set(v) != set(keys) for v in scores.values()):
        raise ValueError("Incomplete matched scores")
    prompts = sorted({rows[k]["id"] for k in keys})
    counts = [sum(rows[k]["id"] == p for k in keys) for p in prompts]
    if len(set(counts)) != 1:
        raise ValueError("Bootstrap protocol requires the same number of seeds per prompt")
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(prompts), size=(repeats, len(prompts)))
    summary = {}
    for variant, values in scores.items():
        if not all(np.isfinite(list(values.values()))):
            raise ValueError("Nonfinite metric scores")
        deltas = np.array(
            [np.mean([values[k] - scores[baseline][k] for k in keys if rows[k]["id"] == p]) for p in prompts]
        )
        interval = np.quantile(deltas[indices].mean(1), [0.025, 0.975]).tolist() if len(prompts) > 1 else None
        summary[variant] = {
            "mean": float(np.mean(list(values.values()))),
            "paired_delta_vs_baseline": float(deltas.mean()),
            "prompt_cluster_bootstrap_95ci": interval,
            "prompts": len(prompts),
            "seeds_per_prompt": counts[0],
            "videos": len(keys),
        }
    return summary


def run(videos, repo, output, variants, baseline="base", prepare_only=False):
    if len(set(variants)) != len(variants) or baseline not in variants:
        raise ValueError("Variants must be distinct and include the baseline")
    if not (Path(repo) / "vbench/utils.py").is_file():
        raise FileNotFoundError("Invalid VBench repository")
    root, out = Path(videos).resolve(), Path(output)
    generation_protocols = {
        v: json.loads((root / v / "protocol.json").read_text(encoding="utf-8")) for v in variants
    }
    reference = generation_protocols[baseline]
    for variant, protocol in generation_protocols.items():
        for key in (
            "video",
            "prompts",
            "seeds",
            "seed_rule",
            "checkpoint_sha256",
            "backbone_config_sha256",
            "backbone_code",
            "code",
            "environment",
        ):
            if protocol[key] != reference[key]:
                raise ValueError(f"Generation protocol mismatch: {variant}/{key}")
        for key in ("steps", "eta", "guidance", "precision"):
            if protocol["sample"][key] != reference["sample"][key]:
                raise ValueError(f"Sampler mismatch: {variant}/{key}")
    indexed = {v: {r["pair"]: r for r in generated_index(root / v)} for v in variants}
    keys = set(indexed[baseline])
    for variant in variants:
        if set(indexed[variant]) != keys:
            raise ValueError("Incomplete prompt/seed pairing")
        for key in keys:
            for field in ("id", "prompt", "category", "seed", "video"):
                if indexed[variant][key][field] != indexed[baseline][key][field]:
                    raise ValueError(f"Pair metadata mismatch: {variant}/{key}/{field}")
    records = [
        {**r, "variant": v, "video_path": str((root / v / r["path"]).resolve())}
        for v in variants
        for r in indexed[v].values()
    ]
    protocol = {
        "records": records,
        "vbench_source": tree_hashes(repo),
        "dimensions": list(DIMENSIONS),
        "baseline": baseline,
        "environment": environment(),
        "generation_protocols": generation_protocols,
    }
    out.mkdir(parents=True, exist_ok=True)
    if (out / "inputs.json").exists():
        if json.loads((out / "inputs.json").read_text(encoding="utf-8")) != protocol:
            raise ValueError("Evaluation inputs/code/environment changed; choose a new directory")
    elif any(out.iterdir()):
        raise FileExistsError("Nonempty evaluation directory without matching protocol")
    write_json(out / "inputs.json", protocol)
    if prepare_only:
        print(f"Verified {len(keys)} pairs across {len(variants)} variants")
        return
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("VBench evaluation requires CUDA")
    if not (Path(repo) / "vbench/utils.py").is_file():
        raise FileNotFoundError("Invalid VBench repository")
    sys.path.insert(0, str(Path(repo).resolve()))
    from vbench.utils import init_submodules

    mapping = {r["video_path"]: (r["variant"], r["pair"]) for r in records}
    summary = {}
    for dimension in DIMENSIONS:
        module = importlib.import_module("vbench." + dimension)
        info = [
            {"prompt_en": r["prompt"], "dimension": [dimension], "video_list": [r["video_path"]]}
            for r in records
        ]
        input_file = out / f"{dimension}-input.json"
        write_json(input_file, info)
        # Recompute instead of silently reusing stale metric caches.
        submodules = init_submodules([dimension])
        result = getattr(module, "compute_" + dimension)(str(input_file), "cuda", submodules[dimension])
        write_json(out / f"{dimension}.json", result)
        scores = {v: {} for v in variants}
        for item in result[1]:
            variant, key = mapping[str(Path(item["video_path"]).resolve())]
            if key in scores[variant]:
                raise ValueError("Duplicate VBench video result")
            scores[variant][key] = float(item["video_results"])
        summary[dimension] = paired_summary(scores, indexed[baseline], baseline)
        write_json(out / "summary.json", summary)
        print(dimension, summary[dimension], flush=True)
        torch.cuda.empty_cache()
    cache = Path(os.environ.get("VBENCH_CACHE_DIR", Path.home() / ".cache/vbench"))
    cache_files = sorted(p for p in cache.rglob("*") if p.is_file() and p.suffix in (".pt", ".pth", ".ckpt"))
    hub = Path(torch.hub.get_dir()) / "checkpoints"
    cache_files += sorted(hub.glob("*.pth"))
    write_json(out / "metric-weight-hashes.json", {str(p): sha256(p) for p in cache_files})
    write_json(
        out / "statistics.json",
        {
            "bootstrap_replicates": 2000,
            "seed": 42,
            "unit": "prompt cluster; all seeds kept together",
            "interval": "percentile 95%",
            "scope": "prompt/sample variation only; not independent training-run uncertainty",
            "motion_warning": "Dynamic degree is motion prevalence; larger is not universally better.",
        },
    )
