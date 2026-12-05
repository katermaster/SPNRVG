"""Unified command line; heavyweight dependencies are imported only when needed."""

import argparse
import json

from .config import load_config


def main(argv=None):
    parser = argparse.ArgumentParser(prog="spnrvg", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("doctor", "check-data", "train", "sample", "export-reference"):
        sub = commands.add_parser(name)
        sub.add_argument("--config", default="configs/full.yaml")
        if name == "doctor":
            sub.add_argument("--load-model", action="store_true")
        elif name == "check-data":
            sub.add_argument("--check-files", action="store_true")
            sub.add_argument("--decode", action="store_true")
        elif name == "train":
            sub.add_argument("--resume")
        elif name == "sample":
            sub.add_argument("--prompts", required=True)
            sub.add_argument("--out", required=True)
            sub.add_argument("--adapter")
            sub.add_argument("--seeds", type=int, nargs="+", default=[1100, 2200, 3300])
        else:
            sub.add_argument("--out", required=True)
    commands.add_parser("params")
    sub = commands.add_parser("index-videos")
    sub.add_argument("--videos", required=True)
    sub.add_argument("--out", required=True)
    sub = commands.add_parser("vbench")
    sub.add_argument("--videos", required=True)
    sub.add_argument("--repo", default="external/VBench")
    sub.add_argument("--out", required=True)
    sub.add_argument("--variants", nargs="+", default=["base", "full"])
    sub.add_argument("--baseline", default="base")
    sub.add_argument("--prepare-only", action="store_true")
    for name in ("spectral", "fvd"):
        sub = commands.add_parser(name)
        sub.add_argument("--real", required=True)
        sub.add_argument("--generated", required=True)
        sub.add_argument("--out", required=True)
    sub = commands.add_parser("extract-i3d")
    sub.add_argument("--manifest", required=True)
    sub.add_argument("--weights", required=True)
    sub.add_argument("--out", required=True)
    sub.add_argument("--device", default="cuda")
    sub = commands.add_parser("paired-metrics")
    sub.add_argument("--pairs", required=True)
    sub.add_argument("--out", required=True)
    sub.add_argument("--device", default="cpu")
    sub = commands.add_parser("detection-metrics")
    sub.add_argument("--predictions", required=True)
    sub.add_argument("--out", required=True)
    a = parser.parse_args(argv)
    config = load_config(a.config) if hasattr(a, "config") else None
    result = None
    if a.command == "params":
        from .model import SPNR

        result = {"trainable_parameters": sum(p.numel() for p in SPNR().parameters())}
    elif a.command in ("doctor", "check-data", "export-reference"):
        from . import prepare

        if a.command == "doctor":
            result = prepare.doctor(config, a.load_model)
        elif a.command == "check-data":
            result = prepare.check_data(config, a.check_files, a.decode)
        else:
            result = prepare.export_reference(config, a.out)
    elif a.command == "train":
        from .train import run

        run(config, a.resume)
    elif a.command == "sample":
        from .sample import run

        run(config, a.prompts, a.out, a.seeds, a.adapter)
    elif a.command == "vbench":
        from .evaluate import run

        run(a.videos, a.repo, a.out, a.variants, a.baseline, a.prepare_only)
    else:
        from . import metrics

        if a.command == "index-videos":
            metrics.index_generated(a.videos, a.out)
        elif a.command == "spectral":
            result = metrics.spectral_drift(a.real, a.generated, a.out)
            result = {k: v for k, v in result.items() if k != "inputs"}
        elif a.command == "extract-i3d":
            metrics.extract_i3d(a.manifest, a.weights, a.out, a.device)
        elif a.command == "fvd":
            result = metrics.evaluate_fvd(a.real, a.generated, a.out)
        elif a.command == "paired-metrics":
            result = metrics.paired_metrics(a.pairs, a.out, a.device)
            result = {k: v for k, v in result.items() if k != "per_video"}
        elif a.command == "detection-metrics":
            result = metrics.detection_metrics(a.predictions, a.out)
    if result is not None:
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
