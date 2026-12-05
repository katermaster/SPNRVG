# SPNRVG

**Spectral Prior-Guided Noise Refinement for Video Generation**  
Wenbin Yan, Miao Fan, and Chen Ma

SPNRVG implements a lightweight, spectrum-conditioned residual adapter for a
**frozen VideoCrafter2** video diffusion backbone. It combines multi-resolution
spatial Fourier descriptors, timestep-conditioned refinement, and spectral and
temporal reconstruction objectives. The default adapter has **518,404 trainable
parameters**; the pretrained backbone remains frozen.

[Manuscript](SPNRVG/docs/manuscript.pdf) ·
[Method](SPNRVG/docs/METHOD.md) ·
[Evaluation](SPNRVG/docs/EVALUATION.md) ·
[Reproducibility](SPNRVG/docs/REPRODUCIBILITY.md) ·
[Validation](SPNRVG/docs/VALIDATION.md)

![Architecture of the SPNR spectral prior and noise refinement modules](SPNRVG/docs/assets/architecture.png)

## Overview

The implementation provides:

- **Spectral prior extraction:** spatial FFT and multi-resolution pooling of
  frozen U-Net features, followed by a compact learned projection.
- **Noise refinement:** timestep-conditioned modulation and factorized spatial
  and temporal convolutions, with a zero-initialized residual output.
- **Adapter training:** noise prediction loss and optional spectral/temporal
  reconstruction losses. Frozen VAE parameters preserve input gradients needed
  by the auxiliary objectives.
- **Controlled experiments:** source-disjoint data checks, resumable training,
  six ablation configurations, matched prompt/seed generation, and explicit
  evaluation protocols.

This release uses VideoCrafter2's native **16-frame** setting. It does not provide
temporal extension to 32/64 frames or a VideoLDM implementation. Architectural
details and equation-to-code mappings are in [METHOD.md](SPNRVG/docs/METHOD.md).

## Release status

This is a research implementation associated with the included manuscript.
Training, sampling, and evaluation code are provided; **trained SPNR checkpoints,
raw UCF-Crime videos, and metric model weights are not included**.

Local CPU checks cover the adapter, gradient flow, data contracts, and metric I/O.
They do not establish full GPU integration or reproduce every manuscript table
entry. The original LPIPS/SSIM pairing, composite temporal score, and complete
RTFM training protocol are not recoverable from the released artifacts. See the
[reproducibility matrix](SPNRVG/docs/REPRODUCIBILITY.md) for supported workflows
and remaining requirements. No publication or acceptance status is implied.

## Repository layout

The GitHub repository contains the Python project in an inner **`SPNRVG/`**
directory. Run commands from the directory containing `pyproject.toml`.

```text
SPNRVG/                         # Git repository root
├── README.md                   # This page
├── .github/workflows/ci.yml     # GitHub CPU checks
├── LICENSE
├── CITATION.cff
└── SPNRVG/                     # Python project: run commands here
    ├── pyproject.toml
    ├── src/spnrvg/             # Adapter, training, sampling, and metrics
    ├── configs/                # Full model and controlled ablations
    ├── data/                   # Source splits, clip lists, and example prompts
    ├── requirements/           # Training, evaluation, and development packages
    ├── scripts/                # Source setup, ablations, smoke test, packaging
    ├── tests/                  # CPU correctness tests
    └── docs/                   # Method, evaluation, validation, and manuscript
```

The ZIP stored at the repository root is an initial source snapshot. Use a Git
checkout of `main` for subsequent updates. A standalone source ZIP is already
rooted at the Python project directory; after extracting it, locate `pyproject.toml`
instead of adding another `SPNRVG/` level.

## 1. Installation

### GPU environment

The target server configuration is Linux, Python 3.12, one RTX 5090 with 32 GB
VRAM, PyTorch 2.8.0, torchvision 0.23.0, and CUDA 12.8 wheels. Python 3.10–3.12 is
supported by the package. This refactored release still requires a complete GPU
integration run; actual memory demand depends on the objective and video settings.

```bash
git clone https://github.com/katermaster/SPNRVG.git spnrvg-repo
cd spnrvg-repo/SPNRVG

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128

# eval.txt includes the training dependencies and the additional metrics packages.
python -m pip install -r requirements/eval.txt
python -m pip install -e . --no-deps
python -m pip check
```

For training alone, `requirements/train.txt` can replace `requirements/eval.txt`.
Install all dependencies needed for an experiment **before generating videos**:
the sampling protocol records the installed environment and rejects incompatible
continuation settings. Direct dependencies are pinned; the resolved environment
is also saved with each run.

Use a fresh environment. Do not overlay the old `activate-numeric.sh` package
directory or install VideoCrafter's historical requirements over this setup.
Package builds use an isolated, recent setuptools; the separate runtime pin
supports imports in the older external code.

### CPU development environment

In a separate fresh environment, from the Python project directory:

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . -r requirements/dev.txt \
  opencv-python-headless==4.10.0.84 scikit-learn==1.5.2
python -m unittest discover -s tests -v
```

CPU tests require neither UCF-Crime nor pretrained VideoCrafter2 weights.
Full backbone training and video generation require CUDA.

## 2. External code and pretrained weights

Install the pinned VideoCrafter and VBench source snapshots:

```bash
python scripts/fetch_backbones.py --download
```

If GitHub is unavailable from the server, download the exact snapshots on another
machine and pass their ZIP files:

```bash
python scripts/fetch_backbones.py \
  --videocrafter-zip /path/to/VideoCrafter-main.zip \
  --vbench-zip /path/to/VBench-master.zip
```

| Dependency | Pinned revision |
| --- | --- |
| [VideoCrafter](https://github.com/AILab-CVC/VideoCrafter) | `f6c7f7f28f71d3069a9ee0e002d2f4b019eb78f6` |
| [VBench](https://github.com/Vchitect/VBench) | `fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490` |

The installer verifies file hashes against
[external-lock.json](SPNRVG/external-lock.json) and the source manifests. A newer
`main` ZIP may fail verification even when its filename is unchanged.

Obtain the official [VideoCrafter2 checkpoint](https://huggingface.co/VideoCrafter/VideoCrafter2)
and place it at:

```text
checkpoints/VideoCrafter2/model.ckpt
```

The checkpoint is approximately 6.9 GiB and includes the text encoder. Loading
also needs host RAM for model construction. Source installation does not download
model weights. The loader records the checkpoint hash and loads its state strictly.
Separate VBench/I3D/LPIPS weights are needed only for the corresponding metrics;
see [evaluation setup](SPNRVG/docs/EVALUATION.md).

## 3. Data and local configuration

Obtain UCF-Crime from the [official project](https://www.crcv.ucf.edu/projects/real-world/).
The default data layout, relative to the Python project directory, is:

```text
data/
├── UCF_Crimes/Videos/<category>/<source>.mp4
├── manifests/{train,val,test}.jsonl
├── clips/{train,val}.jsonl
└── prompts/examples.jsonl
```

The repository includes **138 reviewed training clips** from 14 categories and
**25 reviewed validation clips** from 13 categories. The validation subset does
not include Abuse. The source manifests are checked for train/validation/test
overlap. `verified: true` records caption and usability review; it does **not**
provide abnormal-frame labels. See the [data documentation](SPNRVG/data/README.md).

For a new installation using the default paths:

```bash
cp configs/full.yaml configs/local.yaml
```

For an existing AutoDL setup, use the alternative template:

```bash
cp configs/local.example.yaml configs/local.yaml
```

Edit its four machine-specific paths: `vc_repo`, `vc_config`, `weights`, and
`data_root`. For example, if video paths in the manifest start with
`UCF_Crimes/Videos/`, set `data_root` to `/root/autodl-tmp/data`, not to the
`Videos` directory itself. Relative paths are resolved from the working directory;
YAML `extends` paths are resolved from the configuration file's directory.

Validate the metadata and then the selected video files:

```bash
python -m spnrvg check-data --config configs/local.yaml
python -m spnrvg check-data --config configs/local.yaml --check-files --decode
python -m spnrvg doctor --config configs/local.yaml --load-model
```

The first command works without videos. The second decodes every selected clip
and checks file availability, frame bounds, and tensor shape. The third verifies
that the pretrained backbone can be loaded on the GPU.

## 4. Train SPNR

Start with the one-update integration check:

```bash
python scripts/smoke_gpu.py --config configs/local.yaml --out runs/smoke-release
```

It checks a nonzero adapter gradient, saves a checkpoint, evaluates one validation
clip, and generates one video. Inspect `runs/smoke-release/sample/` before a full
run. Use a new smoke output directory on each fresh check.

Train the full configuration:

```bash
mkdir -p logs
set -o pipefail
python -u -m spnrvg train --config configs/local.yaml 2>&1 | tee logs/train-full.log
```

| Setting | Default |
| --- | --- |
| Backbone | Frozen VideoCrafter2 |
| Trainable adapter parameters | 518,404 |
| Clip | 16 frames, 8 fps, 320 × 512 pixels (height × width) |
| Optimizer | AdamW; learning rate `1e-4`; weight decay `0.01` |
| Micro-batch / gradient accumulation | 1 / 4 (effective batch 4) |
| Optimizer updates / seed | 500 / 42 |
| Training precision | BF16 autocast |
| Refinement strength | `adapter.gamma_max: 1.0` |
| Auxiliary losses | `lambda_spec: 0.1`, `lambda_temp: 0.1` |
| Validation | Every 100 updates, with 3 fixed noise repeats |

Outputs are saved to `runs/full/` by default:

| File | Contents |
| --- | --- |
| `run-from-0.json` | Resolved configuration, environment, data and source hashes |
| `train.jsonl` | Loss terms, gradient norm, update time, validation loss, CUDA memory |
| `last.pt` | Latest saved adapter, optimizer state, update, configuration, and input identity |
| `best.pt` | Checkpoint selected by the mean validation total objective |

Resume from a saved checkpoint with the same configuration:

```bash
python -u -m spnrvg train --config configs/local.yaml --resume runs/full/last.pt
```

`train.updates` is the **total target**, not additional updates. To continue a
completed 500-update run, increase it first. Resume verifies configuration,
source code, selected videos, and pretrained weights. Changed objectives, code,
or data require a new run. Logs ahead of the saved checkpoint are backed up
before replay. Use `last.pt` at a matched update budget for controlled ablations;
validation objectives with different loss terms are not directly comparable.

## 5. Controlled ablations

The launcher runs configurations sequentially and releases the GPU between runs:

```bash
python scripts/run_ablation.py --config configs/local.yaml --dry-run
python scripts/run_ablation.py --config configs/local.yaml \
  --variants full diffusion_only no_spectral no_temporal spatial_full spatial_diffusion_only
```

| Variant | Descriptor | Spectral weight | Temporal weight |
| --- | --- | ---: | ---: |
| `full` | Spatial Fourier amplitude | 0.1 | 0.1 |
| `diffusion_only` | Spatial Fourier amplitude | 0 | 0 |
| `no_spectral` | Spatial Fourier amplitude | 0 | 0.1 |
| `no_temporal` | Spatial Fourier amplitude | 0.1 | 0 |
| `spatial_full` | Activation pooling | 0.1 | 0.1 |
| `spatial_diffusion_only` | Activation pooling | 0 | 0 |

The launcher writes to `runs/ablation/<variant>/`, independently of `runs/full/`.
Add `--resume` to continue compatible saved runs. The unadapted baseline requires
no training: omit `--adapter` when sampling. The spatial variants compare the
descriptor at matched loss weights; they do not establish unspecified settings
behind older manuscript table entries.

## 6. Generate matched videos

Use the same prompt manifest, seed list, video shape, precision, sampler, and
guidance for all variants:

```bash
# Frozen VideoCrafter2 baseline
python -u -m spnrvg sample --config configs/local.yaml \
  --prompts data/prompts/examples.jsonl --seeds 1100 2200 3300 \
  --out generated/comparison/base

# VideoCrafter2 + SPNR
python -u -m spnrvg sample --config configs/local.yaml \
  --adapter runs/full/last.pt \
  --prompts data/prompts/examples.jsonl --seeds 1100 2200 3300 \
  --out generated/comparison/full
```

If using the ablation launcher, replace the adapter path with, for example,
`runs/ablation/full/last.pt`.

Sampling uses **DDIM, 50 denoising steps, eta 0, and guidance 7.5**. The default
`sample.gamma_factor` is **0.5**, multiplying the checkpoint's training strength.
The native backbone prediction dtype is preserved. Both conditional and
unconditional branches are refined before classifier-free guidance.

The 13 example prompts are training-source captions for pipeline demonstrations,
not an independent test set. Three seed bases produce 39 videos per variant.
The actual seed is `seed_base + prompt_index`; preserve prompt order. For a
scientific benchmark, fix a suitable evaluation prompt set before inspecting
generated results.

Each output directory contains `protocol.json`, MP4 videos, and per-video JSON
records with hashes, prompts, seeds, time, and CUDA allocation. Repeating the
same command skips completed, hash-verified outputs. Changed settings require
a new output directory. Historical `{adapter, args, step}` checkpoints are
supported for sampling, but are not treated as fully recorded training-resume
states for this release.

## 7. Evaluation

### Paired VBench dimensions

```bash
export VBENCH_CACHE_DIR="$PWD/checkpoints/vbench"

# Verify paired inputs before loading metric models.
python -m spnrvg vbench --videos generated/comparison --repo external/VBench \
  --variants base full --out evaluation/comparison --prepare-only

# Compute the official metrics.
python -m spnrvg vbench --videos generated/comparison --repo external/VBench \
  --variants base full --out evaluation/comparison
```

Report **subject consistency**, **motion smoothness**, and **dynamic degree**
separately. The wrapper calls the official implementations and records per-video
results, paired differences, and 95% prompt-cluster bootstrap intervals. Dynamic
degree measures motion prevalence and is not a universal quality ranking.
Metric weights may download on first use; configure the
[offline caches](SPNRVG/docs/EVALUATION.md#2-vbench) beforehand on restricted networks.
With custom source locations, replace `external/VBench` with the installed path.

### Spectral drift and other metrics

```bash
python -m spnrvg export-reference --config configs/local.yaml --out generated/reference
python -m spnrvg index-videos --videos generated/comparison/full \
  --out generated/comparison/full/videos.jsonl
python -m spnrvg spectral --real generated/reference/videos.jsonl \
  --generated generated/comparison/full/videos.jsonl --out evaluation/spectral-full.json
```

This example uses the 13-category validation subset and is a validation diagnostic.
For a baseline comparison, also index `generated/comparison/base` and use the
**same real reference manifest**. Do not change sample budgets or category sets
between models.

| Metric command | Required input / scope |
| --- | --- |
| `vbench` | Complete matched prompt/seed video groups and official metric weights |
| `spectral` | Matching real/generated categories, clip shape, and fps; category-averaged spectral W1 |
| `extract-i3d` + `fvd` | Trusted, hash-identified I3D weights and matched extraction protocols |
| `paired-metrics` | Genuinely aligned reference/prediction videos for LPIPS and SSIM |
| `detection-metrics` | Aligned frame-level labels and anomaly scores for AUC/AP |

Full commands, data schemas, formulas, and aggregation conventions are in
[EVALUATION.md](SPNRVG/docs/EVALUATION.md). Matching a text prompt or random seed
does not establish LPIPS/SSIM alignment with a real video. The release does not
invent a composite temporal score or supply the missing RTFM detector-training
pipeline. A small validation sample is useful for checking the evaluation path,
not for a well-powered publication benchmark.

## 8. Tests and packaging

```bash
python -m spnrvg params
python -m spnrvg check-data
python -m unittest discover -s tests -v

# Install development tools if not already present.
python -m pip install -r requirements/dev.txt
python -m ruff check src tests scripts
python -m ruff format --check src tests scripts
python scripts/build_release.py
```

The source archive is created at `dist/SPNRVG-v0.1.0-source.zip` inside the Python
project. It excludes datasets, weights, generated videos, environments, caches,
and the locally retained legacy code. It includes per-file SHA-256 checksums.

The public test suite normally reports **18 passed and 1 skipped** when OpenCV
and scikit-learn are installed. The skip is the legacy forward-parity check,
whose old local source file is intentionally excluded. CPU tests exercise toy
backbones for gradient and dtype contracts; they do not substitute for a real
VideoCrafter2 GPU run. Consult [VALIDATION.md](SPNRVG/docs/VALIDATION.md) for the
observed local checks and [GitHub Actions](https://github.com/katermaster/SPNRVG/actions)
for actual remote run status.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `pyproject.toml`, `configs/full.yaml`, or script not found | Enter the inner `SPNRVG/` Python project directory. |
| Missing `cv2`, Decord, Lightning, or NumPy/SciPy import problems | Confirm `python` and `python -m pip` use the new environment; remove historical package overlays from that shell. |
| Backbone checkpoint not found | Check `paths.weights` and confirm the file is the VideoCrafter2 checkpoint. |
| Bare `Killed` / SIGKILL | Inspect host/container RAM limits and other jobs; this alone does not diagnose GPU OOM. |
| CUDA out of memory | Inspect competing GPU jobs and peak-memory logs; micro-batch is already 1. Record any experimental setting changes. |
| Source ZIP hash mismatch | Use the pinned external revision; a same-named current `main` ZIP may contain different files. |
| Existing output / protocol mismatch | Reuse identical inputs to continue, or choose a new output directory for changed settings. |
| Lock remains after a killed process | Confirm the owner process has stopped before removing the specific `.training.lock` or `.sampling.lock`. |

For detailed recovery notes, see [VALIDATION.md](SPNRVG/docs/VALIDATION.md).

## Citation and license

If you use this implementation, cite the software using
[CITATION.cff](SPNRVG/CITATION.cff) and cite the manuscript using its verified bibliographic
information. Until a publication record exists, do not assign a journal venue
or DOI to the manuscript.

```bibtex
@misc{yan2026spnrvg,
  author = {Yan, Wenbin and Fan, Miao and Ma, Chen},
  title = {SPNRVG: Spectral Prior-Guided Noise Refinement for Video Generation},
  year = {2026},
  howpublished = {Software repository},
  url = {https://github.com/katermaster/SPNRVG},
  note = {Version 0.1.0; report the commit used in experiments}
}
```

Original SPNRVG code is distributed under the [MIT License](SPNRVG/LICENSE).
VideoCrafter, VBench, model weights, and UCF-Crime retain their respective
licenses and terms. See [THIRD_PARTY.md](SPNRVG/docs/THIRD_PARTY.md).
Contributions and bug reports are welcome; include the exact command, configuration,
environment, and traceback. See [CONTRIBUTING.md](SPNRVG/CONTRIBUTING.md).
