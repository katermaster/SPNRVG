# Third-party dependencies and attribution

- [VideoCrafter2](https://github.com/AILab-CVC/VideoCrafter): frozen generator,
  native VAE, text conditioning, and DDIM sampler. Source is installed externally
  at the revision in `external-lock.json`; retain its license and notices.
- [VBench](https://github.com/Vchitect/VBench): official subject consistency,
  motion smoothness, and dynamic degree implementations. Its dependent DINO,
  AMT, and RAFT code/weights retain their respective terms.
- [LPIPS](https://github.com/richzhang/PerceptualSimilarity): reference-based
  perceptual similarity. We invoke the package rather than copy its source.
- [StyleGAN-V](https://github.com/universome/stylegan-v/blob/master/src/metrics/frechet_video_distance.py):
  documented TorchScript I3D interface used by the FVD extraction wrapper.
- [Original FVD](https://github.com/google-research/google-research/tree/master/frechet_video_distance):
  distributional metric reference. Its TensorFlow implementation is a distinct
  backend and is not silently mixed with the TorchScript features.
- [PyTorch](https://pytorch.org/get-started/previous-versions/): the CUDA 12.8
  installation command follows the official 2.8.0 distribution.
- [UCF-Crime](https://www.crcv.ucf.edu/projects/real-world/): videos must be
  obtained separately. No dataset license is replaced by this project's MIT license.

The MIT license in the repository covers original SPNRVG code only. Model weights,
data, source snapshots, and the included manuscript/figures retain their original
rights; their inclusion or external use does not transfer those rights.
