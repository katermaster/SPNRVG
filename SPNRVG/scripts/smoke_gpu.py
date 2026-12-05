"""Run a real one-update train and one-video sample smoke test on the server."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

from spnrvg.config import load_config
from spnrvg.io import read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/local.yaml")
    parser.add_argument("--out", default="runs/smoke-release")
    a = parser.parse_args()
    output = Path(a.out)
    if output.exists():
        raise FileExistsError("Use a new smoke-test output directory")
    output.mkdir(parents=True)
    config = load_config(a.config)
    config["train"].update(updates=1, accumulation=1, eval_every=1, save_every=1, val_repeats=1)
    # A smoke test uses one existing validation clip, not a new scientific split.
    validation = output / "one-val-clip.jsonl"
    write_jsonl(validation, read_jsonl(config["paths"]["val_clips"])[:1])
    config["paths"]["val_clips"] = str(validation)
    config["paths"]["output"] = str(output / "training")
    config_path = output / "smoke.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    command = [sys.executable, "-u", "-m", "spnrvg"]
    subprocess.run(command + ["train", "--config", str(config_path)], check=True)
    record = json.loads((output / "training/train.jsonl").read_text().splitlines()[-1])
    if record["grad_norm"] <= 0:
        raise RuntimeError("No nonzero adapter gradient observed")
    prompts = output / "one-prompt.jsonl"
    write_jsonl(
        prompts,
        [
            {
                "id": "smoke",
                "category": "demonstration",
                "prompt": "A fixed surveillance camera observes people walking along a street.",
            }
        ],
    )
    subprocess.run(
        command
        + [
            "sample",
            "--config",
            str(config_path),
            "--adapter",
            str(output / "training/last.pt"),
            "--prompts",
            str(prompts),
            "--seeds",
            "42",
            "--out",
            str(output / "sample"),
        ],
        check=True,
    )
    print("GPU smoke test completed. This is an integration check, not a reported experiment.")


if __name__ == "__main__":
    main()
