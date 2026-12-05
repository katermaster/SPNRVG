# Evaluation protocols

Evaluation settings in this release are explicit and versioned through input,
source, weight, and environment records. These definitions do not retroactively
validate scores whose original computation is unavailable.

## 1. Inputs and pairing

Text-to-video comparisons pair **prompt ID and random seed**, with identical
sampler settings. They do not pair a generated frame with a ground-truth scene.
Every group must contain the same pairs; missing, duplicate, or changed outputs
cause an error. Use evaluation prompts fixed before inspecting generated outputs.
The example training-source prompts are for pipeline validation only.

`index-videos` produces a JSONL manifest. Each line includes `id`, `pair`,
`category`, `path`, `seed`, and `sha256`. Paths are relative to the manifest file.
For a custom reference set, supply the same schema without `pair`/`seed`, using
unique IDs, real categories, and exact selected clips. All frames are decoded;
evaluation does not silently select a favorable subset.

## 2. VBench

```bash
export VBENCH_CACHE_DIR="$PWD/checkpoints/vbench"
python -m spnrvg vbench --videos generated/comparison --repo external/VBench \
  --variants base full --baseline base --out evaluation/comparison --prepare-only
python -m spnrvg vbench --videos generated/comparison --repo external/VBench \
  --variants base full --baseline base --out evaluation/comparison
```

The official metric implementations are used without substituting homemade
scores. Report all three separately:

| Dimension | Interpretation | Feature/model dependency |
| --- | --- | --- |
| Subject consistency | Visual identity consistency | DINO ViT-B/16 |
| Motion smoothness | Frame interpolation consistency | AMT-S |
| Dynamic degree | Fraction of videos classified as dynamic | RAFT |

The official pinned VBench `init_submodules` can download required weights. On a
restricted network, populate the expected caches first. Common locations in this
snapshot are `amt_model/amt-s.pth` and `raft_model/models/raft-things.pth` under
`VBENCH_CACHE_DIR`; DINO also uses the PyTorch Hub cache. The wrapper records local
weight hashes after evaluation. Follow the pinned VBench download locations and
licenses; renaming arbitrary checkpoints is not a valid substitute.

The summary reports equal-video means and matched differences. Percentile 95%
intervals use 2,000 prompt-cluster bootstrap replicates with seed 42, keeping all
seeds of one prompt together. With one prompt no interval is reported. These
intervals describe prompt/sample variability, not retraining variability. Do not
interpret 16 frames as 16 independent experimental units. Dynamic degree should
be interpreted with scene motion and consistency, not maximized in isolation.

The manuscript's old composite temporal score has no recoverable aggregation
definition; this implementation deliberately has no command that reproduces it.

## 3. Spectral drift

```bash
python -m spnrvg export-reference --config configs/local.yaml --out generated/reference
python -m spnrvg index-videos --videos generated/comparison/full \
  --out generated/comparison/full/videos.jsonl
python -m spnrvg spectral --real generated/reference/videos.jsonl \
  --generated generated/comparison/full/videos.jsonl --out evaluation/spectral-full.json
```

For RGB values in `[-1,1]`, compute the orthonormal spatial FFT of each channel and
frame, normalize amplitude by its spatial sum plus `1e-8`, and calculate
`d_t = mean_channels(sum_frequency_bins(abs(A_(t+1)-A_t)))`. For each category,
pool its adjacent-frame values, compute the one-dimensional Wasserstein distance
between generated and real populations, then average categories equally.

The result records category-wise distances and transition counts. Resolution,
frame count, and fps must match, as must the category sets. The released reviewed
reference subset contains 13 categories, so the example computes a **13-category
validation diagnostic**, not a 14-category official-test result. First-frame
spectral-change plots are a different diagnostic. Reference exports use H.264;
use one fixed export/codec protocol across comparisons.

## 4. I3D features and FVD

Obtain a trusted StyleGAN-V-compatible `i3d_torchscript.pt` separately. The
[StyleGAN-V reference](https://github.com/universome/stylegan-v/blob/master/src/metrics/frechet_video_distance.py)
uses a TorchScript I3D detector with `rescale=True`, `resize=True`, and
`return_features=True`. We use this explicit backend; it is not asserted to be
the unknown backend of the manuscript's old FVD table.

```bash
python -m spnrvg extract-i3d --manifest generated/reference/videos.jsonl \
  --weights checkpoints/i3d_torchscript.pt --out evaluation/real-i3d.npz
python -m spnrvg extract-i3d --manifest generated/comparison/full/videos.jsonl \
  --weights checkpoints/i3d_torchscript.pt --out evaluation/full-i3d.npz
python -m spnrvg fvd --real evaluation/real-i3d.npz \
  --generated evaluation/full-i3d.npz --out evaluation/fvd-full.json
```

Input is FP32 `B,C,T,H,W` RGB in `[0,255]`; preprocessing is delegated to the
hash-identified I3D implementation. Features must be `B,D`, before softmax.
Frame count is fixed to 16. The feature archive records extraction protocol and
checkpoint hash; differing protocols are rejected.

Fréchet distance uses mean features and sample covariance (`N-1` denominator):
`||mu_r-mu_g||² + tr(C_r+C_g-2*(C_r^(1/2) C_g C_r^(1/2))^(1/2))`.
Square roots use symmetric eigenvalue decompositions in float64. Small negative
eigenvalues caused by rounding are clipped to zero. Actual real/generated counts
are recorded. Keep the real population and generated sample budget fixed across
models. A 25-video validation reference set is useful for a smoke test, not a
well-powered publication benchmark; covariance estimation is noisy at small N.

## 5. Reference-based LPIPS and SSIM

Provide aligned reconstructions, conditional predictions with genuine reference
alignment, or another explicitly justified paired task. The same text prompt or
random seed alone does not establish alignment with real surveillance frames.

Example `pairs.jsonl` (replace paths and explanation with actual evidence):

```json
{"id":"clip001","reference":"reference/clip001.mp4","prediction":"reconstruction/clip001.mp4","aligned":true,"alignment_basis":"same source clip, timestamps and geometry; one-step reconstruction at the recorded noise level"}
```

```bash
python -m spnrvg paired-metrics --pairs pairs.jsonl \
  --out evaluation/paired-reconstruction.json --device cuda
```

- LPIPS: AlexNet, version 0.1, RGB `[-1,1]`.
- SSIM: RGB `[0,1]`, data range 1, Gaussian weights, sigma 1.5, population
  covariance; the scikit-image implementation uses its standard stabilizers.
- Per-frame values are averaged within each video, then videos are weighted
  equally. Frame count, geometry, and fps must match exactly.
- The alignment declaration is necessary metadata, not automated proof that the
  scene content is truly paired. Archive the reconstruction protocol as well.

## 6. Downstream anomaly detection

This release computes AUC/AP from **already aligned frame-level predictions**.
It does not silently invent the missing RTFM augmentation mixture, feature
extractor, training seeds, or event annotations.

Save `labels` and `scores` as equal-length one-dimensional arrays in an NPZ file:
labels are official normal=0 / anomalous=1 ground truth, scores are anomaly
scores in matching frame order. Do not pad or interpolate here to hide mismatch.

```bash
python -m spnrvg detection-metrics --predictions rtfm-test-predictions.npz \
  --out evaluation/rtfm-test.json
```

For a complete downstream study, train the detector using a fixed feature
extractor, identical real-data splits, controlled synthetic budgets, verified
event labels, and independent training seeds. Preserve video/frame IDs and the
official test alignment in the detector artifacts. Caption-review flags in this
repository cannot supply abnormal-frame labels.

## 7. Efficiency reporting

Training logs distinguish peak allocated and reserved CUDA memory and record
per-update training time excluding validation. Sampling sidecars time denoising
plus decoding after text conditioning; they exclude model loading and video
encoding. CUDA synchronization brackets timings. These are measured fields, not
predicted speedups. For a comparison, fix hardware, precision, shapes, guidance,
and sample counts; exclude initial warmup samples and report the exclusion rule.
