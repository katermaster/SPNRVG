"""Differentiable reconstruction objectives, manuscript Eqs. (7)--(12)."""

import torch


def amplitude(x, eta=1e-8):
    """Per-frame, per-channel normalized spatial Fourier amplitude."""
    if eta <= 0:
        raise ValueError("eta must be positive")
    a = torch.fft.fft2(x.float(), norm="ortho").abs()
    return a / (a.sum((-2, -1), keepdim=True) + eta)


def reconstruct_latent(refined, noisy, alpha, scale=1.0):
    """Invert q_sample, including VideoCrafter2's native scale_arr[t]."""
    alpha = torch.as_tensor(alpha, device=noisy.device).float().reshape(-1, 1, 1, 1, 1)
    scale = torch.as_tensor(scale, device=noisy.device).float().reshape(-1, 1, 1, 1, 1)
    if not torch.isfinite(alpha).all() or ((alpha <= 0) | (alpha > 1)).any():
        raise ValueError("alpha_bar must be finite and in (0,1]")
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Native latent scale must be positive and finite")
    return (noisy.float() - (1 - alpha).sqrt() * refined.float()) / (alpha.sqrt() * scale)


def objective(
    refined, noise, noisy, alpha, target, decode, encode, lambda_spec=0.1, lambda_temp=0.1, scale=1.0
):
    """Return total and unweighted component scalars; preserve VAE input gradients.

    Frozen VAE parameters must not require gradients. Only reference encodings
    use no_grad. Disabled losses are skipped (an efficiency fix to legacy code).
    """
    if lambda_spec < 0 or lambda_temp < 0:
        raise ValueError("Loss weights cannot be negative")
    diffusion = (refined.float() - noise.float()).square().mean()
    components = {
        "diffusion": diffusion,
        "spectral": diffusion.new_zeros(()),
        "temporal": diffusion.new_zeros(()),
    }
    if lambda_spec == lambda_temp == 0:
        return diffusion, components
    decoded = decode(reconstruct_latent(refined, noisy, alpha, scale))
    per_clip = diffusion.new_zeros(refined.shape[0])
    if lambda_spec:
        spec = (amplitude(decoded) - amplitude(target)).abs().sum((-2, -1)).mean((1, 2))
        per_clip = per_clip + lambda_spec * spec
        components["spectral"] = spec.mean()
    if lambda_temp:
        predicted = encode(decoded)
        with torch.no_grad():
            reference = encode(target)
        if predicted.shape[2] < 2:
            raise ValueError("Temporal supervision requires at least two encoded frames")
        temporal = (predicted.diff(dim=2) - reference.diff(dim=2)).abs().mean((1, 2, 3, 4))
        per_clip = per_clip + lambda_temp * temporal
        components["temporal"] = temporal.mean()
    return diffusion + (alpha.float().flatten() * per_clip).mean(), components
