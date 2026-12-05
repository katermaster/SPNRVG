# Reproducibility status

This project implements the proposed method and explicit evaluation workflows.
It does not certify previously reported numbers without their raw artifacts.

| Component | Release status | Remaining external requirement |
| --- | --- | --- |
| SPM/FNR, scaling, losses | Implemented; CPU correctness tests | Full pretrained-backbone GPU integration run |
| 138/25 reviewed clip lists | Included with original review metadata | Licensed source videos |
| Training and matched loss ablations | Configurations and executable pipeline | Actual 500-update runs/checkpoints |
| Video generation and paired comparisons | Implemented; native dtype preserved | VideoCrafter2 repository and pretrained checkpoint |
| VBench dimensions | Official implementation wrapper | Metric weights and GPU verification |
| Spectral drift | Eq. (13) implemented with explicit conventions | Appropriate real/generated evaluation populations |
| FVD | I3D extraction and feature-distribution comparison | Trusted I3D checkpoint and adequate sample budget |
| LPIPS / SSIM | Implemented for declared aligned pairs | Actual pairing/reconstruction protocol |
| Composite temporal score | Not defined | Original formula and per-video inputs, or removal from manuscript |
| RTFM downstream training | Not provided by historical project | Feature extractor, mixture/event-label protocol, training code and runs |
| Downstream AUC / AP | Evaluation implemented | Aligned predictions and official frame labels |
| Efficiency claims | Parameter count verified; timing/memory logging implemented | Matched real GPU benchmarks |

## Differences from the experimental scripts

1. Server paths are configuration values; no project module assumes `/root` or a
   particular user's desktop.
2. Disabled auxiliary losses are not computed. This preserves the active objective
   but can change runtime/memory relative to legacy code that computed unused losses.
3. Resume requires exact code, configuration, source-video and checkpoint hashes.
   Legacy checkpoints remain usable for sampling; legacy training state is not
   treated as a fully recorded run of this refactored release.
4. Native latent scaling and native sampler dtype are explicit. Sampling follows
   the later corrected precision path, not the early FP32-return experiment.
5. Runtime, memory, loss components, gradient norm, and data provenance are recorded.
6. The example prompts are new demonstration inputs from training-source captions;
   they must not be called an independent test set or substituted for old prompts.
7. TF32 is disabled explicitly. Deterministic algorithms can be requested in the
   config; they may reject unsupported kernels and do not guarantee cross-version
   or cross-hardware bitwise identity.

## Releasing trained results

For each result row, provide the adapter checkpoint SHA-256, complete resolved
configuration, update number, inference strength, seed list, prompt manifest,
generated-video manifest/hashes, real reference set, metric source/weight identity,
and per-video outputs. Preserve independent training-run identities separately
from generation seeds. Publish large artifacts through a suitable model/data
release rather than committing them to the Git source tree.
