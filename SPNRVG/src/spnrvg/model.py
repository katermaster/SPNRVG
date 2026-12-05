"""Paper Eqs. (2)--(6). Parameter names retain legacy checkpoint compatibility."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SPNR(nn.Module):
    """Refine B,Cz,T,H,W noise using B,C,T,H,W frozen features.

    ``n`` is the original one-based diffusion timestep, not a DDIM loop index.
    Fourier operations are spatial only. The default branch has 518,404 parameters.
    """

    def __init__(self, feature_channels=320, latent_channels=4, steps=1000, gamma_max=1.0, spatial=False):
        super().__init__()
        if steps < 1 or not math.isfinite(gamma_max) or gamma_max < 0:
            raise ValueError("Invalid diffusion horizon or refinement strength")
        self.steps, self.gamma_max, self.spatial = steps, gamma_max, spatial
        self.feature_channels, self.latent_channels = feature_channels, latent_channels
        d = 64
        self.prior = nn.Sequential(nn.LayerNorm(21 * feature_channels), nn.Linear(21 * feature_channels, d))
        self.time = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.mod = nn.Linear(2 * d, 2 * d)
        self.project = nn.Conv3d(latent_channels, d, 1)
        self.norm = nn.GroupNorm(8, d)
        self.conv = nn.Sequential(
            nn.Conv3d(d, d, (1, 3, 3), padding=(0, 1, 1)),
            nn.SiLU(),
            nn.Conv3d(d, d, (3, 1, 1), padding=(1, 0, 0)),
            nn.SiLU(),
        )
        self.out = nn.Conv3d(d, latent_channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, base, features, n):
        if base.ndim != 5 or features.ndim != 5:
            raise ValueError("Expected B,C,T,H,W tensors")
        if base.shape[0] != features.shape[0] or base.shape[2:] != features.shape[2:]:
            raise ValueError("Backbone feature batch/time/spatial shape mismatch")
        if features.shape[1] != self.feature_channels or base.shape[1] != self.latent_channels:
            raise ValueError("Unexpected channel count")
        n = torch.as_tensor(n, device=base.device).reshape(-1).expand(base.shape[0])
        if not torch.isfinite(n).all() or ((n < 1) | (n > self.steps) | (n != n.long())).any():
            raise ValueError("Expected integer one-based timesteps in [1,N]")
        h = features.float()
        if not self.spatial:
            h = torch.log1p(torch.fft.fftshift(torch.fft.fft2(h, norm="ortho"), dim=(-2, -1)).abs())
        b, c, t, y, x = h.shape
        h = h.permute(0, 2, 1, 3, 4).reshape(b * t, c, y, x)
        q = torch.cat([F.adaptive_avg_pool2d(h, r).flatten(1) for r in (1, 2, 4)], dim=-1).reshape(b, t, -1)
        p = self.prior(q.to(base.dtype))
        freq = torch.exp(-math.log(10000) * torch.arange(32, device=n.device) / 32)
        phase = n.float()[:, None] * freq[None]
        e = self.time(torch.cat([phase.sin(), phase.cos()], -1).to(base.dtype))
        a, bias = self.mod(torch.cat([p, e[:, None].expand(-1, t, -1)], -1)).chunk(2, -1)
        a, bias = [v.transpose(1, 2)[..., None, None] for v in (a, bias)]
        u = self.project(base)
        delta = self.out(u + self.conv((1 + a.tanh()) * self.norm(u) + bias))
        gamma = self.gamma_max * (1 - n.float() / self.steps)
        return base + gamma[:, None, None, None, None] * delta
