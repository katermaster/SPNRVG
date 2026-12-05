# Validation record

Release candidate: **0.1.0**. Validation date: **2026-12-05**.

## Checks performed locally

The local correctness environment was Windows, Python 3.12.0, PyTorch
2.4.1+cpu, and NumPy 1.26.4. This is a CPU development check, not the target
AutoDL/CUDA environment.

| Check | Observed result |
| --- | --- |
| Unit and file-level integration tests | 19 tests passed |
| Historical SPNR forward parity | Exact equality for both spectral and spatial descriptors |
| Parameter count | 518,404 trainable parameters |
| Auxiliary-gradient behavior | Spectral and temporal gradients reach the adapter through the frozen toy VAE; backbone parameters remain frozen |
| Zero-residual sampling | Toy-backbone output and native dtype preserved |
| Metric I/O | Synthetic-video decode, spectral comparison, TorchScript feature archive, and Fréchet computation passed |
| Input integrity | Changed video hashes, changed captions, different sampler settings, and different feature-extractor identities rejected |
| Data metadata | 138 training clips, 25 validation clips, source-disjoint partitions; validation contains 13 categories |
| Package build/install | Pure-Python wheel built and installed into an isolated test environment; installed CLI executed |
| External source installation | 52 VideoCrafter files and 3,315 VBench files installed from local ZIPs after per-file SHA-256 verification |
| Formatting/static checks | Ruff check and formatting check passed |
| Clean source archive | All file hashes and local documentation links checked; installed CLI/data checks passed; 18 tests passed with the expected legacy-snapshot test skipped |

The feature-extractor fixture is a tiny test module, **not I3D**. Synthetic
fixtures test the data path and numerical contracts; their scores are not
experimental evidence. The historical parity test uses a locally retained
legacy file and is expected to skip in the public source archive, which excludes
the old `main/` directory. OpenCV and scikit-learn tests require their respective
optional dependencies; the GitHub workflow installs both.

The wheel was built offline with a recent setuptools using the available bundled
build runtime, then installed without downloading dependencies into a separate
environment sharing the existing CPU scientific packages. A fresh internet-based
installation of the entire pinned Linux environment was not performed locally.

## Checks still requiring the server

No CUDA GPU, full VideoCrafter2 checkpoint, or complete source videos were
available to this local verification run. Therefore this release does not yet
claim a successful full-backbone GPU training run, an RTX 5090 runtime/memory
benchmark, or reproduction of every manuscript table value. Real I3D, LPIPS,
and VBench weight-based integration also remains to be executed.

After the README installation and path setup, run these commands in a fresh
server environment:

```bash
python -m spnrvg check-data --config configs/local.yaml --check-files --decode
python -m spnrvg doctor --config configs/local.yaml --load-model
python scripts/smoke_gpu.py --config configs/local.yaml --out runs/smoke-release
```

The last command performs one update with one validation clip, checks for a
nonzero adapter gradient, saves its checkpoint, and generates one 16-frame video
using that checkpoint. The resulting `runs/smoke-release/sample/` video should
decode normally. This small run is an integration check only. Use the standard
500-update configuration for experiments, preserving all run metadata.

For future release validation:

```bash
python -m unittest discover -s tests -v
python -m ruff check src tests scripts
python -m ruff format --check src tests scripts
python -m spnrvg check-data
python scripts/build_release.py
```

The included GitHub Actions workflow is configured for Python 3.10 and 3.12 on
Linux. Its presence is not evidence of an executed CI run; no remote CI status
is claimed for this local delivery.

## Troubleshooting the previous AutoDL issues

- **Missing `cv2`, Decord, or Lightning:** activate the new environment and install
  `requirements/train.txt` with that environment's `python -m pip`. Check
  `python -c "import sys; print(sys.executable)"` before changing packages.
- **NumPy recursion or mixed imports:** use the fresh environment rather than
  inheriting `activate-numeric.sh` or a historical `PYTHONPATH` overlay. The
  release uses NumPy 1.26.4 and SciPy 1.14.1 in its target dependency file.
- **A bare `Killed` or SIGKILL:** check the process/container host-memory limit
  and competing jobs. This is not sufficient evidence of GPU memory exhaustion.
  Loading a 6.9 GiB checkpoint still needs additional construction-time RAM.
- **CUDA out of memory:** inspect the recorded peak memory and other GPU jobs.
  The default micro-batch is already one; accumulation increases effective batch
  size without batching four clips in memory. Any change in video shape or loss
  computation defines a different experimental configuration and must be recorded.
- **A lock remains after a killed process:** confirm the owning process has ended
  before removing the lock named in the README, then resume with the same inputs.
  Do not erase completed videos or checkpoints to bypass a protocol mismatch.
- **External checkpoint deprecation warnings:** a warning alone is not failure.
  Judge completion using exit status, the saved checkpoint/log, and the decoded
  output video. Keep full logs when a traceback occurs.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the boundary between code
correctness, a server integration check, and a reproducible scientific result.
