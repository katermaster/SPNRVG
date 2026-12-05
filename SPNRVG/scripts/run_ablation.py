"""Launch matched adapter ablations sequentially; each process releases its GPU."""

import argparse
import copy
import subprocess
import sys
from pathlib import Path

import yaml

from spnrvg.config import load_config
from spnrvg.train import resume_options

VARIANTS = {
    "full": (False, 0.1, 0.1),
    "diffusion_only": (False, 0.0, 0.0),
    "no_spectral": (False, 0.0, 0.1),
    "no_temporal": (False, 0.1, 0.0),
    "spatial_full": (True, 0.1, 0.1),
    "spatial_diffusion_only": (True, 0.0, 0.0),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/full.yaml")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS)[:4])
    parser.add_argument("--output-root", default="runs/ablation")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args()
    if len(set(a.variants)) != len(a.variants):
        raise ValueError("Duplicate variants")
    base = load_config(a.config)
    generated = Path("configs/.generated")
    generated.mkdir(exist_ok=True)
    for name in a.variants:
        c = copy.deepcopy(base)
        c["name"] = name
        c["adapter"]["spatial"], c["train"]["lambda_spec"], c["train"]["lambda_temp"] = VARIANTS[name]
        c["paths"]["output"] = str(Path(a.output_root) / name)
        config = generated / f"{name}.yaml"
        config.write_text(yaml.safe_dump(c, sort_keys=False), encoding="utf-8")
        command = [sys.executable, "-u", "-m", "spnrvg", "train", "--config", str(config)]
        checkpoint = Path(c["paths"]["output"]) / "last.pt"
        if a.resume and checkpoint.is_file():
            import torch

            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if "config" not in state or resume_options(state["config"]) != resume_options(c):
                raise ValueError(f"Existing checkpoint settings differ for {name}; choose a new output root")
            if state["step"] >= c["train"]["updates"]:
                print("Already at target:", name)
                continue
            command += ["--resume", str(checkpoint)]
        print(" ".join(command), flush=True)
        if not a.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
