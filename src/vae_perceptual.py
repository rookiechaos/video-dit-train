"""Frozen, locally weighted LPIPS for video reconstruction training."""

import math
from pathlib import Path

import torch

from src.benchmark_results import weights_sha256


class _LPIPSAlex:
    """Reproduce the LPIPS v0.1 squared distance as a norm over five feature maps."""

    def __init__(self, path):
        if not path or not Path(path).is_file():
            raise ValueError("lpips_alex requires a local alexnet_weights file (alexnet-owt-7be5be79.pth).")
        try:
            import lpips
            from torchvision.models import alexnet
        except ImportError as exc:
            raise RuntimeError("Install lpips==0.1.4 and a compatible torchvision for lpips_alex.") from exc

        # Construct only the feature graph. Never fetch ImageNet weights or initialize a classifier.
        with torch.device("meta"):
            self.net = alexnet(weights=None).features[:-1]
        state = torch.load(path, map_location="cpu", weights_only=True)
        features = {k.removeprefix("features."): v for k, v in state.items() if k.startswith("features.")}
        self.net.load_state_dict(features, assign=True)
        self.net.eval().requires_grad_(False)
        self.scale = lpips.ScalingLayer()
        self.normalize = lpips.normalize_tensor
        calibration = Path(lpips.__file__).parent / "weights" / "v0.1" / "alex.pth"
        linear = torch.load(calibration, map_location="cpu", weights_only=True)
        self.factors = []
        for i, channels in enumerate((64, 192, 384, 256, 256)):
            weight = linear[f"lin{i}.model.1.weight"]
            if weight.shape != (1, channels, 1, 1) or not torch.isfinite(weight).all() or (weight < 0).any():
                raise ValueError("LPIPS requires finite nonnegative per-channel calibration weights.")
            self.factors.append(weight.sqrt())
        self.digest = weights_sha256({**features, **linear, **self.scale.state_dict()})

    def residual(self, frames: torch.Tensor) -> torch.Tensor:
        x = self.scale(frames)
        parts = []
        for layer in self.net:
            x = layer(x)
            if isinstance(layer, torch.nn.ReLU):
                ref, cand = self.normalize(x).chunk(2)
                # LPIPS sums calibrated channels and averages spatial locations per layer.
                factor = self.factors[len(parts)] / math.sqrt(x.shape[-2] * x.shape[-1])
                parts.append(((cand - ref) * factor).flatten(1))
        return torch.cat(parts, dim=1)


def _normalize_features(x: torch.Tensor) -> torch.Tensor:
    # Zero vectors are common after ReLU. Keep the derivative of sqrt finite there.
    length = x.square().sum(dim=1, keepdim=True).clamp_min(1e-20).sqrt()
    return x / (length + 1e-10)


class PerceptualLoss:
    """Evaluate LPIPS v0.1 on matched frames without advancing the training RNG."""

    def __init__(self, path: str, device: torch.device, seed: int, frames: int = 4):
        with torch.random.fork_rng(devices=[]):
            self.alex = _LPIPSAlex(path)
        self.alex.net.to(device).eval().requires_grad_(False)
        self.alex.scale.to(device).eval().requires_grad_(False)
        self.alex.factors = [weight.to(device) for weight in self.alex.factors]
        self.alex.normalize = _normalize_features
        for layer in self.alex.net:
            if isinstance(layer, torch.nn.ReLU):
                layer.inplace = False
        self.digest = self.alex.digest
        self.seed = seed
        self.frames = frames

    def __call__(self, x: torch.Tensor, reconstruction: torch.Tensor, step: int) -> torch.Tensor:
        if min(x.shape[-2:]) < 31:
            raise ValueError("LPIPS requires frames of at least 31x31 pixels.")
        batch, _, length, _, _ = x.shape
        # The absolute step determines the draw, including when resuming a run.
        rng = torch.Generator(device="cpu").manual_seed((self.seed + step) % 2**64)
        indices = torch.cat([
            i * length + torch.randperm(length, generator=rng, device="cpu")[:self.frames]
            for i in range(batch)
        ]).to(x.device)

        def select(video):
            return video.transpose(1, 2).flatten(0, 1).index_select(0, indices).float()

        paired = torch.cat((select(x.detach()), select(reconstruction)))
        return self.alex.residual(paired).square().sum(dim=1).mean()
