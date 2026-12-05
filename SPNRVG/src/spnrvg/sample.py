"""Paired text-to-video generation with crash-safe, hash-checked continuation."""

import json
import re
import time
from pathlib import Path

import torch

from .backbone import autocast, load_adapter, load_model, require_cuda
from .io import environment, read_jsonl, sha256, tree_hashes, write_json
from .train import seed_all


def prompt_rows(path):
    rows = read_jsonl(path)
    ids = set()
    for r in rows:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", str(r.get("id", ""))) or r["id"] in ids:
            raise ValueError("Prompt IDs must be unique safe filenames")
        if not isinstance(r.get("prompt"), str) or not r["prompt"].strip():
            raise ValueError("Empty prompt")
        if not isinstance(r.get("category"), str) or not r["category"].strip():
            raise ValueError("Category is required for stratified spectral evaluation")
        ids.add(r["id"])
    return rows


def run(config, prompts, output, seeds, adapter=None):
    import imageio.v3 as iio

    p, v, s = config["paths"], config["video"], config["sample"]
    if len(set(seeds)) != len(seeds) or not seeds or any(x < 0 or x >= 2**31 for x in seeds):
        raise ValueError("Supply distinct nonnegative seed bases below 2**31")
    rows = prompt_rows(prompts)
    require_cuda(s["precision"])
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    protocol = {
        "video": v,
        "sample": s,
        "prompts": rows,
        "seeds": seeds,
        "seed_rule": "seed_base + prompt_index",
        "environment": environment(),
        "checkpoint_sha256": sha256(p["weights"]),
        "backbone_config_sha256": sha256(p["vc_config"]),
        "adapter_sha256": sha256(adapter) if adapter else None,
        "code": tree_hashes(Path(__file__).parent),
        "backbone_code": tree_hashes(p["vc_repo"]),
    }
    proto_path = out / "protocol.json"
    if proto_path.exists():
        if json.loads(proto_path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("Generation settings or inputs changed; choose a new output directory")
    elif any(out.iterdir()):
        raise FileExistsError("Nonempty output without a protocol; choose a new directory")
    write_json(proto_path, protocol)
    lock = out / ".sampling.lock"
    with lock.open("x", encoding="utf-8") as handle:
        handle.write(str(__import__("os").getpid()))
    bridge = None
    try:
        model = load_model(p["vc_repo"], p["vc_config"], p["weights"])
        if adapter:
            bridge, metadata = load_adapter(adapter, model, s["gamma_factor"])
            bridge.install()
            write_json(out / "adapter.json", metadata)
        from lvdm.models.samplers.ddim import DDIMSampler

        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.no_grad(), autocast("cuda", s["precision"]):
            for seed_base in seeds:
                for index, row in enumerate(rows):
                    pair = f"{row['id']}__seed{seed_base}"
                    video, sidecar = out / f"{pair}.mp4", out / f"{pair}.json"
                    if video.exists() and sidecar.exists():
                        record = json.loads(sidecar.read_text(encoding="utf-8"))
                        if record["sha256"] != sha256(video):
                            raise ValueError(f"Existing video content changed: {video}")
                        continue
                    if video.exists():
                        raise RuntimeError(
                            f"Incomplete video/metadata pair: {video}; inspect before restarting"
                        )
                    seed = seed_base + index
                    seed_all(seed)
                    cond = model.get_learned_conditioning([row["prompt"]])
                    uc = model.get_learned_conditioning([""])
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    began = time.perf_counter()
                    z, _ = DDIMSampler(model).sample(
                        S=s["steps"],
                        batch_size=1,
                        shape=[4, v["frames"], v["height"] // 8, v["width"] // 8],
                        conditioning=cond,
                        unconditional_conditioning=uc,
                        unconditional_guidance_scale=s["guidance"],
                        eta=s["eta"],
                        fps=torch.tensor([v["fps"]], device="cuda"),
                        verbose=False,
                    )
                    x = model.decode_first_stage_2DAE(z)[0].float().clamp(-1, 1)
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - began
                    peak = torch.cuda.max_memory_allocated()
                    array = ((x.permute(1, 2, 3, 0) + 1) * 127.5).byte().cpu().numpy()
                    temporary = out / f"{pair}.partial.mp4"
                    iio.imwrite(
                        temporary,
                        array,
                        fps=v["fps"],
                        codec="libx264",
                        pixelformat="yuv420p",
                        macro_block_size=1,
                    )
                    # Publish metadata first; absence of final mp4 permits safe regeneration.
                    write_json(
                        sidecar,
                        {
                            **row,
                            "pair": pair,
                            "seed": seed,
                            "seed_base": seed_base,
                            "path": video.name,
                            "sha256": sha256(temporary),
                            "video": v,
                            "denoise_decode_seconds": seconds,
                            "peak_allocated_bytes": peak,
                        },
                    )
                    temporary.replace(video)
                    print(f"Generated {pair}: {seconds:.2f}s", flush=True)
    finally:
        if bridge:
            bridge.close()
        lock.unlink(missing_ok=True)
