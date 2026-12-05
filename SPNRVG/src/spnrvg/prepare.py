"""Reference export and local dependency/data diagnostics."""

from pathlib import Path

from .data import datasets
from .io import environment, sha256, write_json, write_jsonl
from .model import SPNR


def check_data(config, check_files=False, decode=False):
    train, val = datasets(config, check_files=check_files or decode)
    report = {}
    for name, dataset in (("train", train), ("val", val)):
        report[name] = {
            "clips": len(dataset),
            "sources": len({r["source"] for r in dataset.rows}),
            "categories": sorted({dataset.sources[r["source"]]["category"] for r in dataset.rows}),
        }
        if decode:
            for i in range(len(dataset)):
                video, _ = dataset[i]
                if tuple(video.shape) != (
                    3,
                    config["video"]["frames"],
                    config["video"]["height"],
                    config["video"]["width"],
                ):
                    raise ValueError("Decoded shape mismatch")
    report.update(
        source_disjoint=True,
        file_existence_checked=check_files or decode,
        all_selected_clips_decoded=decode,
        label_scope="Reviewed captions; anomaly_present remains unannotated",
    )
    return report


def doctor(config, check_model=False):
    report = {
        "environment": environment(),
        "adapter_parameters": sum(p.numel() for p in SPNR().parameters()),
        "data": check_data(config),
        "external_files": {k: Path(config["paths"][k]).is_file() for k in ("vc_config", "weights")},
    }
    if check_model:
        import torch

        from .backbone import Bridge, load_model, require_cuda

        require_cuda(config["train"]["precision"])
        p = config["paths"]
        model = load_model(p["vc_repo"], p["vc_config"], p["weights"])
        bridge = Bridge(model)
        report["model_loaded"] = True
        report["gpu_allocated_bytes"] = torch.cuda.memory_allocated()
        bridge.close()
    return report


def export_reference(config, output):
    import imageio.v3 as iio

    train, val = datasets(config, check_files=True)
    out = Path(output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Reference export requires a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for i, row in enumerate(val.rows):
        video, _ = val[i]
        array = ((video.permute(1, 2, 3, 0).clamp(-1, 1) + 1) * 127.5).round().byte().numpy()
        path = out / f"reference_{i:04d}.mp4"
        iio.imwrite(
            path,
            array,
            fps=config["video"]["fps"],
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=1,
        )
        records.append(
            {
                "id": f"ref_{i:04d}",
                "path": path.name,
                "source": row["source"],
                "category": val.sources[row["source"]]["category"],
                "sha256": sha256(path),
                "start_seconds": row["start_seconds"],
                "split": "val",
            }
        )
    write_jsonl(out / "videos.jsonl", records)
    write_json(
        out / "export.json",
        {
            "config": config,
            "codec": "libx264/yuv420p",
            "scope": "validation reference set; not an official-test benchmark",
        },
    )
    return {"manifest": str(out / "videos.jsonl"), "videos": len(records)}
