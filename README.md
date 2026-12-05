# SPNRVG

**Spectral Prior-Guided Noise Refinement for Video Generation**  
Wenbin Yan, Miao Fan, and Chen Ma

SPNRVG implements a spectrum-conditioned residual adapter for a frozen
[VideoCrafter2](https://github.com/AILab-CVC/VideoCrafter) video diffusion model.
The adapter combines multi-resolution Fourier descriptors, timestep conditioning,
and complementary spectral and temporal reconstruction losses. The default
configuration contains **518,404 trainable parameters**.

![SPNR architecture](docs/assets/architecture.png)

[Manuscript](docs/manuscript.pdf) · [Method and implementation](docs/METHOD.md) ·
[Evaluation protocols](docs/EVALUATION.md) · [Validation status](docs/VALIDATION.md)

## Release scope

This release provides training, checkpoint resume, paired video generation,
ablation configurations, metric computation, and CPU correctness tests. It
consolidates the experimental scripts associated with manuscript revision 47.

**Reproducing the implementation is distinct from reproducing every manuscript
number.** The original adapter checkpoints and complete evaluation provenance
are not included. The manuscript's LPIPS/SSIM pairing and composite temporal
score were not specified, and its complete RTFM training protocol is unavailable.
This repository does not manufacture those settings or claim that its new metric
outputs reproduce the manuscript table entries. See the explicit
[reproducibility matrix](docs/REPRODUCIBILITY.md).

## Requirements

- Linux, Python 3.10–3.12; Python 3.12 is the target server environment.
- A CUDA GPU for VideoCrafter2 and VBench. The recorded experimental hardware was
  one RTX 5090 with 32 GB memory; the new release has not been rerun on that GPU.
- PyTorch 2.8.0, torchvision 0.23.0, CUDA 12.8 wheels for the target configuration.
- Sufficient host RAM for the approximately 6.9 GiB backbone checkpoint and model
  construction. Memory mapping reduces checkpoint copies but does not eliminate
  construction-time memory use.
- Separately obtained UCF-Crime videos and pretrained weights. No video data,
  model checkpoints, or external implementation source is redistributed here.

CPU unit tests do not require the dataset or pretrained models.

## Installation

Run the commands below **from the repository root**. Relative configuration paths
are resolved from the working directory, while `extends` is relative to its YAML file.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/train.txt
python -m pip install -e . --no-deps
```

Use a fresh environment instead of the historical `activate-numeric.sh` or
`PYTHONPATH` package overlays. Do not install VideoCrafter's old requirements over
this environment: they pin an older PyTorch build. The release pins direct
dependencies; every run also records the installed environment. The complete
Linux dependency set still needs the GPU integration check described below.
Build isolation installs a recent setuptools for package metadata; the runtime
setuptools pin in `requirements/train.txt` supports the older external imports.

For CPU development only:

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . -r requirements/dev.txt
python -m unittest discover -s tests -v
```

## Obtain the backbone and evaluation code

External snapshots are pinned in [external-lock.json](external-lock.json). The
installer verifies every file against the original experimental source archive.

```bash
# Download source only from the official repositories.
python scripts/fetch_backbones.py --download

# Alternative for a server without reliable GitHub access:
python scripts/fetch_backbones.py \
  --videocrafter-zip /path/to/VideoCrafter-main.zip \
  --vbench-zip /path/to/VBench-master.zip
```

Expected revisions:

| Dependency | Revision |
| --- | --- |
| VideoCrafter | `f6c7f7f28f71d3069a9ee0e002d2f4b019eb78f6` |
| VBench | `fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490` |

Place the official [VideoCrafter2 checkpoint](https://huggingface.co/VideoCrafter/VideoCrafter2)
at `checkpoints/VideoCrafter2/model.ckpt`, or configure an existing location.
The entire checkpoint is hashed and loaded strictly. The text encoder is part of
the checkpoint; do not substitute a Stable Diffusion or VideoLDM checkpoint.

## Prepare UCF-Crime

Obtain UCF-Crime from its [official project](https://www.crcv.ucf.edu/projects/real-world/).
Use the included source-level partitions and reviewed clip lists:

```text
data/
├── UCF_Crimes/Videos/<category>/<source>.mp4
├── manifests/{train,val,test}.jsonl
├── clips/{train,val}.jsonl
└── prompts/examples.jsonl
```

The release includes **138 training clips and 25 validation clips**, with no
source-video overlap between train, validation, and test. Training covers 14
categories; the reviewed validation subset covers 13 and excludes Abuse.
`verified: true` records caption/usability review, **not** temporal anomaly
annotation. Do not use these fields as downstream abnormal-frame labels.

```bash
python -m spnrvg check-data
python -m spnrvg check-data --check-files --decode
```

The first command validates metadata without requiring videos. The second reads
every selected clip and checks duration, shape, and file availability. Source
videos are hashed before training. See [data/README.md](data/README.md).

For an existing AutoDL installation, copy `configs/local.example.yaml` to
`configs/local.yaml` and edit the four external paths. Use `--config
configs/local.yaml` in the following commands.

## Train

```bash
python -m spnrvg doctor --config configs/local.yaml
python -m spnrvg doctor --config configs/local.yaml --load-model
python scripts/smoke_gpu.py --config configs/local.yaml --out runs/smoke-release
python -u -m spnrvg train --config configs/local.yaml
```

The smoke check performs one optimizer update, validates a nonzero adapter
gradient, and generates one video. Inspect that video before a full run; it is
an integration check, not an experiment result.

The default protocol is 16 frames, 8 fps, 320×512 resolution, 500 optimizer
updates, micro-batch 1, accumulation 4, AdamW at `1e-4`, and BF16. Training uses
`gamma_max=1`, `lambda_spec=lambda_temp=0.1`, and seed 42. Three fixed validation
noise repeats are evaluated every 100 updates; they are not independent training
runs. Model selection uses the mean validation total objective within each run.

Artifacts in `runs/full/`:

| Artifact | Contents |
| --- | --- |
| `run-from-0.json` | Resolved config, environment, data/backbone/source hashes |
| `train.jsonl` | Loss components, gradient norm, update time, allocated/reserved GPU memory |
| `last.pt` | Latest saved adapter, optimizer, update number, configuration, input identity |
| `best.pt` | Lowest validation-objective checkpoint within this run |

Resume at a saved optimizer-update boundary:

```bash
python -u -m spnrvg train --config configs/local.yaml --resume runs/full/last.pt
```

`updates` is the **total** target, not an additional count. Increase it before
resuming an already completed 500-update run. Resume checks configuration, source
code, selected videos, and pretrained weights. Existing runs are never silently
overwritten. Changes to data, losses, precision, or code require a new run.
Training logs after the saved checkpoint are backed up before replaying updates.

## Run controlled ablations

```bash
python scripts/run_ablation.py --config configs/local.yaml --dry-run
python scripts/run_ablation.py --config configs/local.yaml \
  --variants full diffusion_only no_spectral no_temporal spatial_full spatial_diffusion_only
```

| Configuration | Spectral descriptor | Spectral loss | Temporal loss |
| --- | --- | ---: | ---: |
| `full` | Yes | 0.1 | 0.1 |
| `diffusion_only` | Yes | 0 | 0 |
| `no_spectral` | Yes | 0 | 0.1 |
| `no_temporal` | Yes | 0.1 | 0 |
| `spatial_full` | Activation pooling | 0.1 | 0.1 |
| `spatial_diffusion_only` | Activation pooling | 0 | 0 |

The two spatial configurations make descriptor comparisons possible at matched
loss weights. They do not retroactively define the unspecified settings of the
manuscript's old spatial-adapter score. Compare `last.pt` at the same update budget
for the 500-update study; best validation objectives across different losses are
not directly comparable.

## Generate matched videos

Use the same prompt file, ordered seed bases, resolution, precision, sampler, and
guidance for every variant. The example prompt file contains 13 training-source
captions covering the validation-reference categories; it is a demonstration
protocol, not the historical held-out evaluation set.

```bash
python -u -m spnrvg sample --config configs/local.yaml \
  --prompts data/prompts/examples.jsonl --seeds 1100 2200 3300 \
  --out generated/comparison/base

python -u -m spnrvg sample --config configs/local.yaml \
  --adapter runs/full/last.pt \
  --prompts data/prompts/examples.jsonl --seeds 1100 2200 3300 \
  --out generated/comparison/full
```

DDIM uses 50 steps, eta 0, and guidance 7.5. The default inference factor is 0.5,
so a checkpoint trained with `gamma_max=1` samples with 0.5. Change
`sample.gamma_factor` to 1.0 to examine the full training strength in a **new**
output directory. Native sampler dtype is preserved. Conditional and
unconditional predictions are both refined before classifier-free guidance.

Each video has a sidecar with its prompt, seed, hash, generation time, and GPU
allocation. Repeating a command skips completed, hash-verified videos. If a process
was forcibly killed, check that it has stopped before removing its `.sampling.lock`
or `.training.lock`; these locks prevent concurrent writers.

Historical `last.pt` files with `adapter`, `args`, and `step` can be loaded for
sampling. Legacy training resume is intentionally not inferred from incomplete
old metadata. Bitwise equality with an old server run is not guaranteed.

## Evaluate

Install the evaluation dependencies and configure the VBench model cache:

```bash
python -m pip install -r requirements/eval.txt
export VBENCH_CACHE_DIR="$PWD/checkpoints/vbench"
python -m spnrvg vbench --videos generated/comparison \
  --repo external/VBench --variants base full --out evaluation/comparison
```

This calls the official implementations of subject consistency, motion smoothness,
and dynamic degree. Outputs include per-video results, paired differences, and
prompt-cluster bootstrap intervals. Metric weights may need a separate download;
see [evaluation setup and offline caches](docs/EVALUATION.md). No composite
temporal score is synthesized. Dynamic degree is motion prevalence, not a
universal quality ranking.

Additional commands implement class-wise spectral drift, TorchScript I3D/FVD,
aligned LPIPS/SSIM, and frame-level AUC/AP:

```bash
python -m spnrvg export-reference --config configs/local.yaml --out generated/reference
python -m spnrvg index-videos --videos generated/comparison/full \
  --out generated/comparison/full/videos.jsonl
python -m spnrvg spectral --real generated/reference/videos.jsonl \
  --generated generated/comparison/full/videos.jsonl --out evaluation/spectral-full.json
```

For complete commands and input schemas, read [docs/EVALUATION.md](docs/EVALUATION.md).
All evaluation code calculates values from supplied files; manuscript scores are
never hard-coded as metric outputs.

## Tests and contribution

```bash
python -m unittest discover -s tests -v
python -m ruff check src tests scripts
python scripts/build_release.py
```

CPU tests cover native latent scaling, zero-initialized identity, timestep bounds,
VAE input-gradient flow, frozen-backbone behavior, checkpoint compatibility, data
leakage guards, analytic Fréchet cases, and paired statistics. GitHub Actions runs
CPU tests when the repository is pushed; that workflow has not been executed on
GitHub for this release and does not certify a full GPU experiment. See
[CONTRIBUTING.md](CONTRIBUTING.md) and [docs/VALIDATION.md](docs/VALIDATION.md).

The source-only archive is written to `dist/SPNRVG-v0.1.0-source.zip`. Local legacy
files under `main/` are retained for comparison and ignored by Git and the release
builder. Do not upload the parent workspace, datasets, caches, or checkpoints.

## Citation and license

Citation metadata is provided in [CITATION.cff](CITATION.cff). The included paper
is a manuscript; no acceptance, DOI, or journal publication is asserted.

Original SPNRVG code is licensed under the [MIT License](LICENSE). VideoCrafter,
VBench, I3D/LPIPS model weights, and UCF-Crime retain their own licenses and terms.
See [third-party acknowledgements](docs/THIRD_PARTY.md).
