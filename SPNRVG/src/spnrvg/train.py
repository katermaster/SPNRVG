"""Single-GPU adapter training with reproducible update-boundary resume."""

import copy
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from .backbone import Bridge, autocast, load_model, require_cuda
from .data import datasets
from .io import environment, sha256, tree_hashes, write_json, write_jsonl
from .losses import objective


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def signature(config):
    """Content identity is independent of machine-specific absolute paths."""
    p = config["paths"]
    train, val = datasets(config, check_files=True)
    print("Hashing backbone weights and selected source videos for provenance...", flush=True)
    return {
        "inputs": {
            k: sha256(p[k])
            for k in (
                "weights",
                "vc_config",
                "train_manifest",
                "val_manifest",
                "test_manifest",
                "train_clips",
                "val_clips",
            )
        },
        "videos": {
            r["source"]: sha256(dataset.root / dataset.sources[r["source"]]["path"])
            for dataset in (train, val)
            for r in dataset.rows
        },
        "implementation": tree_hashes(Path(__file__).parent),
        "videocrafter": tree_hashes(p["vc_repo"]),
    }


def resume_options(config):
    options = copy.deepcopy(config)
    options.pop("paths")
    options.pop("name")
    options.pop("sample")
    options["train"].pop("updates")
    return options


def atomic_checkpoint(path, value):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def run(config, resume=None):
    p, t, v = config["paths"], config["train"], config["video"]
    train, val = datasets(config, check_files=True)
    require_cuda(t["precision"])
    out = Path(p["output"])
    out.mkdir(parents=True, exist_ok=True)
    if not resume and any(out.iterdir()):
        raise FileExistsError(f"Output is not empty: {out}; use a new directory or --resume")
    lock = out / ".training.lock"
    with lock.open("x", encoding="utf-8") as handle:
        handle.write(str(os.getpid()))
    bridge = None
    try:
        identity = signature(config)
        saved = torch.load(resume, map_location="cpu", weights_only=True) if resume else None
        if saved and (
            saved.get("signature") != identity or resume_options(saved["config"]) != resume_options(config)
        ):
            raise ValueError(
                "Resume configuration/code/input hash mismatch; use a new run for changed experiments"
            )
        start = int(saved["step"]) if saved else 0
        if start >= t["updates"]:
            raise ValueError("updates is the TOTAL target and must exceed the saved step")
        seed_all(t["seed"])
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(t["deterministic"])
        model = load_model(p["vc_repo"], p["vc_config"], p["weights"])
        bridge = Bridge(model, config["adapter"]["spatial"], config["adapter"]["gamma_max"])
        optimizer = torch.optim.AdamW(bridge.adapter.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
        best = float("inf")
        if saved:
            bridge.adapter.load_state_dict(saved["adapter"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            best = saved["best"]
        log_path = out / "train.jsonl"
        if resume and log_path.exists():
            records = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
            if any(r["step"] > start for r in records):
                backup = out / f"train-before-resume-{time.time_ns()}.jsonl"
                backup.write_bytes(log_path.read_bytes())
                write_jsonl(log_path, [r for r in records if r["step"] <= start])
        write_json(
            out / f"run-from-{start}.json",
            {
                "config": config,
                "signature": identity,
                "environment": environment(),
                "train_clips": len(train),
                "val_clips": len(val),
                "selection_metric": "mean validation total objective over fixed noise repeats",
                "trainable_parameters": sum(q.numel() for q in bridge.adapter.parameters()),
            },
        )

        def loss_for(dataset, index, dropout):
            x, prompt = dataset[index]
            x = x[None].cuda()
            with autocast("cuda", t["precision"]):
                with torch.no_grad():
                    z = bridge.encode(x)
                    if dropout and random.random() < t["condition_dropout"]:
                        prompt = ""
                    condition = model.get_learned_conditioning([prompt])
                    step = torch.randint(model.num_timesteps, (1,), device="cuda")
                    noise = torch.randn_like(z)
                    noisy = model.q_sample(z, step, noise)
                refined = bridge.predict(noisy, step, condition, fps=torch.full_like(step, v["fps"]))
                scale = model.scale_arr[step] if model.use_scale else 1.0
                loss, components = objective(
                    refined,
                    noise,
                    noisy,
                    model.alphas_cumprod[step],
                    x,
                    bridge.decode,
                    bridge.encode,
                    t["lambda_spec"],
                    t["lambda_temp"],
                    scale,
                )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite objective; no optimizer update was applied")
            return loss, components

        for step in range(start, t["updates"]):
            seed_all(t["seed"] + step)
            bridge.adapter.train()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            began = time.perf_counter()
            totals = {k: 0.0 for k in ("loss", "diffusion", "spectral", "temporal")}
            for _ in range(t["accumulation"]):
                loss, components = loss_for(train, random.randrange(len(train)), True)
                totals["loss"] += loss.item() / t["accumulation"]
                for key, value in components.items():
                    totals[key] += value.item() / t["accumulation"]
                (loss / t["accumulation"]).backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                bridge.adapter.parameters(), t["grad_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            torch.cuda.synchronize()
            record = {
                "step": step + 1,
                **totals,
                "grad_norm": float(grad_norm),
                "update_seconds": time.perf_counter() - began,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
            improved = False
            if (step + 1) % t["eval_every"] == 0 or step + 1 == t["updates"]:
                bridge.adapter.eval()
                scores = []
                with torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    for repeat in range(t["val_repeats"]):
                        torch.manual_seed(t["seed"] + 1000000 + repeat)
                        scores.extend(loss_for(val, i, False)[0].item() for i in range(len(val)))
                record["val_loss"] = sum(scores) / len(scores)
                improved = record["val_loss"] < best
                best = min(best, record["val_loss"])
            # A crash may leave logs ahead of a checkpoint; resume backs those up.
            # Publishing the log first avoids an advanced checkpoint with no log row.
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, allow_nan=False) + "\n")
            if (step + 1) % t["save_every"] == 0 or "val_loss" in record or step + 1 == t["updates"]:
                state = {
                    "format_version": 1,
                    "step": step + 1,
                    "best": best,
                    "adapter": bridge.adapter.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": config,
                    "signature": identity,
                }
                atomic_checkpoint(out / "last.pt", state)
                if improved:
                    atomic_checkpoint(out / "best.pt", state)
            print(json.dumps(record), flush=True)
    finally:
        if bridge:
            bridge.close()
        lock.unlink(missing_ok=True)
