# Method-to-code mapping

The implementation follows the 16-frame VideoCrafter2 formulation in manuscript
revision 47. It does not implement temporal extension or a VideoLDM backbone.

| Paper component | Implementation |
| --- | --- |
| Frozen pretrained denoiser | `backbone.Bridge`, strict `load_model` |
| Original diffusion timestep and native scale, Eqs. (1), (8) | `train.loss_for`, `losses.reconstruct_latent` |
| Residual refinement and gamma, Eq. (2) | `model.SPNR.forward` |
| Spatial FFT, log amplitude, 1/2/4 pooling, Eqs. (3), (4) | `model.SPNR.forward`, `prior` |
| Timestep FiLM and factorized convolutions, Eqs. (5), (6) | `time`, `mod`, `project`, `norm`, `conv`, `out` |
| Noise MSE, Eq. (7) | `losses.objective` |
| Normalized amplitude and spectral loss, Eqs. (9), (10) | `losses.amplitude`, `losses.objective` |
| Temporal latent-feature differences, Eq. (11) | `Bridge.encode`, `losses.objective` |
| Alpha-weighted total loss, Eq. (12) | `losses.objective` |
| Category-averaged spectral W1, Eq. (13) | `metrics.spectral_changes`, `metrics.spectral_drift` |

## Tensor and gradient conventions

- Video tensors are `B,3,T,H,W` in `[-1,1]`. Native clips are 16 frames at 8 fps,
  resized directly by Decord to height 320 and width 512, as in the old loader.
- The VAE is framewise and deterministic (`posterior.mode()`), with its native
  latent scale factor. Frozen VAE weights still transmit input gradients for the
  auxiliary objectives. Non-reentrant activation checkpointing is used per frame.
- Frozen U-Net features are detached. They come from the final output block,
  with 320 channels and the same latent time/spatial layout as the noise prediction.
- FFT and fftshift act only on the final two spatial dimensions; time is not a
  Fourier axis. Descriptor size is `21 * 320`, projected to 64 dimensions.
- The output projection is zero-initialized. `n=t+1` uses the original training
  timestep, and `gamma=gamma_max*(1-n/N)` is zero at `n=N`.
- Native `scale_arr[t]` is applied in q_sample and divided out in reconstruction.
- Spectral loss sums spatial frequency bins and averages channels/time. Temporal
  loss averages feature elements and adjacent-frame transitions. Both are
  weighted by alpha_bar per clip before the batch mean.
- During sampling, refined predictions are returned in the native backbone
  dtype. A zero residual therefore preserves the sampler precision path.
- With classifier-free guidance `s`, residual contributions become
  `gamma*(s*delta_cond + (1-s)*delta_uncond)` because both branches are refined.

## Parameter count

| Component | Parameters |
| --- | ---: |
| Descriptor LayerNorm | 13,440 |
| Descriptor projection | 430,144 |
| Timestep MLP | 8,320 |
| FiLM projection | 16,512 |
| Noise input projection | 320 |
| GroupNorm | 128 |
| Spatial convolution | 36,928 |
| Temporal convolution | 12,352 |
| Output projection | 260 |
| **Total** | **518,404** |

The raw FP32 parameter storage is 1.98 MiB. This is not total GPU memory or
checkpoint size. Auxiliary training additionally executes the decoder and encoder
with input gradients; parameter efficiency alone does not prove runtime efficiency.
