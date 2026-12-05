"""CPU regression tests for the scientific computation, not just import checks."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from spnrvg.backbone import Bridge, load_adapter
from spnrvg.losses import amplitude, objective, reconstruct_latent
from spnrvg.model import SPNR

torch.set_num_threads(2)


class ToyVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Conv2d(3, 4, 1)
        self.dec = nn.Conv2d(4, 3, 1)

    def encode(self, x):
        value = self.enc(x)
        return SimpleNamespace(mode=lambda: value)

    def decode(self, x):
        return self.dec(x)


class ToyBackbone(nn.Module):
    parameterization = "eps"
    encoder_type = "2d"
    num_timesteps = 1000
    scale_factor = 0.18215

    def __init__(self):
        super().__init__()
        self.feature_block = nn.Conv2d(4, 320, 1)
        self.first_stage_model = ToyVAE()
        self.model = SimpleNamespace(diffusion_model=SimpleNamespace(output_blocks=[self.feature_block]))

    @property
    def device(self):
        return self.feature_block.weight.device

    def apply_model(self, z, t, condition, **kwargs):
        b, c, frames, h, w = z.shape
        self.feature_block(z.permute(0, 2, 1, 3, 4).reshape(b * frames, c, h, w))
        return (z * 0.125).bfloat16()


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)

    def test_parameter_count_identity_and_endpoint(self):
        module = SPNR()
        self.assertEqual(sum(p.numel() for p in module.parameters()), 518404)
        base, features = torch.randn(1, 4, 3, 4, 4), torch.randn(1, 320, 3, 4, 4)
        self.assertTrue(torch.equal(module(base, features, [1]), base))
        nn.init.normal_(module.out.weight)
        self.assertTrue(torch.equal(module(base, features, [1000]), base))
        for timestep in (0, 1001, 0.5, float("nan")):
            with self.assertRaises(ValueError):
                module(base, features, timestep)

    def test_normalization_and_spatial_only_fft(self):
        x = torch.randn(2, 3, 4, 8, 8)
        self.assertTrue(torch.allclose(amplitude(x).sum((-2, -1)), torch.ones(2, 3, 4)))
        self.assertTrue(torch.allclose(amplitude(x.flip(2)), amplitude(x).flip(2)))
        self.assertTrue(torch.equal(amplitude(torch.zeros_like(x)), torch.zeros_like(x)))

    def test_native_scale_reconstruction(self):
        z, noise = torch.randn(2, 4, 3, 4, 4), torch.randn(2, 4, 3, 4, 4)
        alpha, scale = torch.tensor([0.8, 0.2]), torch.tensor([0.7, 0.9])
        a, s = alpha[:, None, None, None, None], scale[:, None, None, None, None]
        noisy = a.sqrt() * s * z + (1 - a).sqrt() * noise
        self.assertTrue(torch.allclose(reconstruct_latent(noise, noisy, alpha, scale), z, atol=1e-6))

    def test_auxiliary_vae_gradients_and_optimizer_update(self):
        backbone = ToyBackbone()
        bridge = Bridge(backbone)
        optimizer = torch.optim.AdamW(bridge.adapter.parameters(), lr=1e-3)
        target = torch.randn(1, 3, 3, 4, 4)
        for _ in range(2):
            noisy = torch.randn(1, 4, 3, 4, 4)
            refined = bridge.predict(noisy, torch.tensor([200]), None)
            loss, parts = objective(
                refined,
                torch.randn_like(refined),
                noisy,
                torch.tensor([0.8]),
                target,
                bridge.decode,
                bridge.encode,
                0.1,
                0.1,
                0.7,
            )
            optimizer.zero_grad()
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(bridge.adapter.out.weight.grad.abs().sum().item(), 0)
            self.assertTrue(all(p.grad is None for p in backbone.parameters()))
            optimizer.step()
        self.assertGreater(bridge.adapter.prior[1].weight.grad.abs().sum().item(), 0)
        self.assertGreater(parts["temporal"].item(), 0)
        # Isolate auxiliary gradients from the diffusion objective.
        pred = torch.randn(1, 4, 3, 4, 4, requires_grad=True)
        loss, _ = objective(
            pred,
            pred.detach(),
            pred.detach(),
            torch.tensor([0.8]),
            target,
            bridge.decode,
            bridge.encode,
            0.1,
            0.1,
        )
        loss.backward()
        self.assertGreater(pred.grad.abs().sum().item(), 0)
        bridge.close()

    def test_sampler_dtype_install_and_restore(self):
        model = ToyBackbone()
        z, t = torch.randn(1, 4, 3, 4, 4), torch.tensor([300])
        expected = model.apply_model(z, t, None)
        bridge = Bridge(model)
        bridge.install()
        actual = model.apply_model(z, t, None)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertTrue(torch.equal(actual, expected))
        with self.assertRaises(RuntimeError):
            bridge.install()
        bridge.close()
        self.assertTrue(torch.equal(model.apply_model(z, t, None), expected))

    def test_legacy_checkpoint_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "last.pt"
            module = SPNR()
            torch.save(
                {"adapter": module.state_dict(), "args": {"gamma": 1.0, "spatial": False}, "step": 500}, path
            )
            bridge, meta = load_adapter(path, ToyBackbone(), 0.5)
            self.assertEqual(meta["step"], 500)
            self.assertEqual(bridge.adapter.gamma_max, 0.5)
            for a, b in zip(module.parameters(), bridge.adapter.parameters()):
                self.assertTrue(torch.equal(a, b))
            bridge.close()

    def test_legacy_forward_numerical_parity_when_snapshot_available(self):
        path = Path(__file__).resolve().parents[1] / "main/loss-ablation-package/spnr.py"
        if not path.exists():
            self.skipTest("Historical local snapshot is intentionally excluded from the public release")
        spec = importlib.util.spec_from_file_location("legacy_spnr", path)
        legacy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(legacy)
        for spatial in (False, True):
            old, new = legacy.SPNR(320, 4, spatial=spatial), SPNR(spatial=spatial)
            nn.init.normal_(old.out.weight, std=0.01)
            new.load_state_dict(old.state_dict())
            base, features = torch.randn(1, 4, 3, 4, 4), torch.randn(1, 320, 3, 4, 4)
            self.assertTrue(torch.equal(old(base, features, [300]), new(base, features, [300])))


if __name__ == "__main__":
    unittest.main()
