"""VideoCrafter2 adapter: frozen backbone, native scaling and sampler dtype."""

import gc
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from .model import SPNR


def autocast(device, precision):
    return (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if precision == "bf16" and torch.device(device).type == "cuda"
        else nullcontext()
    )


def require_cuda(precision="bf16"):
    if not torch.cuda.is_available():
        raise RuntimeError("VideoCrafter2 training/sampling requires CUDA; CPU unit tests remain available")
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support BF16; select fp32 or use a supported GPU")


def load_model(repo, config, weights, device="cuda"):
    """Load trusted official weights strictly, without downloading a checkpoint.

    mmap and assign avoid an extra full checkpoint copy when the archive supports
    them. Instantiation still needs host RAM; no low-RAM guarantee is made.
    """
    repo = Path(repo).resolve()
    for path in (repo / "lvdm/models/ddpm3d.py", Path(config), Path(weights)):
        if not path.is_file():
            raise FileNotFoundError(path)
    sys.path.insert(0, str(repo))
    from omegaconf import OmegaConf
    from utils.utils import instantiate_from_config

    model = instantiate_from_config(OmegaConf.load(config).model)
    try:
        saved = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as exc:
        if "mmap" not in str(exc):
            raise
        saved = torch.load(weights, map_location="cpu", weights_only=True)
    state = saved.get("state_dict", saved)
    model.load_state_dict(state, strict=True, assign=True)
    model = model.eval().requires_grad_(False).to(device)
    del state, saved
    gc.collect()
    return model


class Bridge:
    def __init__(self, model, spatial=False, gamma=1.0):
        if model.parameterization != "eps" or model.encoder_type != "2d":
            raise ValueError("Only epsilon prediction with the framewise VideoCrafter2 VAE is supported")
        self.model = model.eval().requires_grad_(False)
        self.adapter = SPNR(320, 4, model.num_timesteps, gamma, spatial).to(model.device)
        self.feature = None
        self.installed = False
        self.original_apply = model.apply_model
        self.hook = model.model.diffusion_model.output_blocks[-1].register_forward_hook(self.capture)

    def capture(self, module, args, output):
        self.feature = output.detach()

    def predict(self, z, t, condition, **kwargs):
        self.feature = None
        with torch.no_grad():
            base = self.original_apply(z, t, condition, **kwargs)
        h = self.feature
        if h is None or h.ndim != 4 or h.shape[0] != z.shape[0] * z.shape[2]:
            raise RuntimeError("Unexpected last-output-block feature layout")
        h = h.reshape(z.shape[0], z.shape[2], *h.shape[1:]).permute(0, 2, 1, 3, 4)
        refined = self.adapter(base.float(), h, t + 1)
        # A zero residual must not change the sampler's precision path.
        return refined.to(base.dtype) if self.installed else refined

    def framewise(self, x, operation):
        b, c, t, h, w = x.shape
        frames = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        outputs = [
            checkpoint(operation, frame, use_reentrant=False) if torch.is_grad_enabled() else operation(frame)
            for frame in frames.split(1)
        ]
        output = torch.cat(outputs)
        return output.reshape(b, t, *output.shape[1:]).permute(0, 2, 1, 3, 4)

    def encode(self, x):
        return (
            self.framewise(x, lambda v: self.model.first_stage_model.encode(v).mode())
            * self.model.scale_factor
        )

    def decode(self, z):
        return self.framewise(z / self.model.scale_factor, self.model.first_stage_model.decode)

    def install(self):
        if self.installed:
            raise RuntimeError("Adapter already installed")
        self.installed = True
        self.model.apply_model = self.predict

    def close(self):
        if self.installed:
            self.model.apply_model = self.original_apply
            self.installed = False
        self.hook.remove()


def load_adapter(path, model, gamma_factor=1.0):
    """Accept this release and historical {adapter,args,step} checkpoints."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "config" in state:
        options = state["config"]["adapter"]
        spatial, gamma = options["spatial"], options["gamma_max"]
    else:
        options = state["args"]
        spatial, gamma = options["spatial"], options["gamma"]
    bridge = Bridge(model, spatial=spatial, gamma=float(gamma) * gamma_factor)
    bridge.adapter.load_state_dict(state["adapter"], strict=True)
    bridge.adapter.eval()
    return bridge, {
        "step": int(state["step"]),
        "spatial": bool(spatial),
        "training_gamma": float(gamma),
        "sampling_gamma": float(gamma) * gamma_factor,
    }
