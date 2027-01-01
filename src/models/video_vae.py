"""A small spatiotemporal VAE for training on RGB clips without pretrained weights."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class _SpatialResidual(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        # Keep at least two channels per group even for a 1 x 1 bottleneck.
        groups = math.gcd(channels // 2, 8)
        self.layers = nn.Sequential(
            nn.GroupNorm(groups, channels), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups, channels), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


class VideoVAE(nn.Module):
    """Compress [B, 3, T, H, W] RGB in [-1, 1] by 1 or 2 in time and 4 or 8 in space.

    The temporal filters see both past and future frames within a clip. Encode
    each independent training window separately when caching posterior means.
    """

    def __init__(self, channels: int = 32, latent_channels: int = 4, *, spatial_compression: int = 8,
                 temporal_compression: int = 2):
        super().__init__()
        if any(type(c) is not int or c < 1 for c in (channels, latent_channels)):
            raise ValueError("VideoVAE channels and latent_channels must be positive integers.")
        if type(spatial_compression) is not int or spatial_compression not in (4, 8):
            raise ValueError("VideoVAE spatial_compression must be 4 or 8.")
        if type(temporal_compression) is not int or temporal_compression not in (1, 2):
            raise ValueError("VideoVAE temporal_compression must be 1 or 2.")
        self.temporal_compression = temporal_compression
        self.spatial_compression = spatial_compression
        self.latent_channels = latent_channels
        hidden = 2 * channels
        # Keep every learned kernel identical across variants. Stride one needs
        # one extra right/bottom pixel to preserve size with a 4x4 kernel.
        stride = spatial_compression // 4
        activation = nn.SiLU() if stride == 2 else nn.Sequential(nn.SiLU(), nn.ZeroPad2d((0, 1, 0, 1)))
        self.spatial_encoder = nn.Sequential(
            nn.Conv2d(3, channels, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(channels, hidden, 4, stride=2, padding=1), _SpatialResidual(hidden), activation,
            nn.Conv2d(hidden, hidden, 4, stride=stride, padding=1), _SpatialResidual(hidden),
        )
        # Apply 1D temporal kernels as Conv2d on [B, C, T, H*W]. A width of
        # one keeps flattened spatial positions independent and works on MPS.
        self.temporal_encoder = nn.Sequential(
            nn.Conv2d(hidden, hidden, (4, 1), stride=(temporal_compression, 1), padding=(1, 0)), nn.SiLU(),
            nn.Conv2d(hidden, 2 * latent_channels, 1),
        )
        self.temporal_decoder = nn.Sequential(
            nn.Conv2d(latent_channels, hidden, (3, 1), padding=(1, 0)), nn.SiLU(),
            nn.Conv2d(hidden, 2 * hidden, 1),
        )
        self.spatial_decoder = nn.Sequential(
            _SpatialResidual(hidden),
            nn.Upsample(scale_factor=2, mode="nearest") if stride == 2 else nn.Identity(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            _SpatialResidual(hidden), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(hidden, channels, 3, padding=1), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(channels, 3, 3, padding=1), nn.Tanh(),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the posterior mean and log variance. No sampling is needed for caching."""
        if x.ndim != 5 or x.shape[1] != 3 or not x.numel() or not x.is_floating_point():
            raise ValueError("VideoVAE expects a nonempty floating-point RGB tensor [B, 3, T, H, W].")
        batch, _, frames, height, width = x.shape
        scale = self.spatial_compression
        if frames % self.temporal_compression or height % scale or width % scale:
            raise ValueError(f"VideoVAE requires frames divisible by {self.temporal_compression} "
                             f"and spatial dimensions divisible by {scale}.")
        features = self.spatial_encoder(x.transpose(1, 2).flatten(0, 1))
        features = features.unflatten(0, (batch, frames)).transpose(1, 2)
        features = features.flatten(3)
        if self.temporal_compression == 1:
            # Align even-indexed windows with the original stride-two encoder.
            features = F.pad(features, (0, 0, 0, 1))
        stats = self.temporal_encoder(features).unflatten(3, (height // scale, width // scale))
        mean, logvar = stats.chunk(2, dim=1)
        return mean, logvar.clamp(-12.0, 8.0)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct frame pairs at the encoder stride and average overlapping predictions."""
        if z.ndim != 5 or z.shape[1] != self.latent_channels or not z.numel() or not z.is_floating_point():
            raise ValueError(f"VideoVAE expects nonempty floating-point latents [B, {self.latent_channels}, T, H, W].")
        batch, _, steps, height, width = z.shape
        features = self.temporal_decoder(z.flatten(3))
        # Both strides use the same learned heads for the start and end of a pair.
        # At stride one frame t receives the start at t and the end at t-1.
        if self.temporal_compression == 1:
            first, second = features.chunk(2, dim=1)
            features = torch.cat((first[:, :, :1], (first[:, :, 1:] + second[:, :, :-1]) * 0.5), dim=2)
        frames = steps * self.temporal_compression
        features = features.transpose(1, 2).reshape(batch * frames, -1, height, width)
        rgb = self.spatial_decoder(features)
        return rgb.unflatten(0, (batch, frames)).transpose(1, 2)

    def forward(self, x: torch.Tensor, *, sample: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, logvar = self.encode(x)
        z = mean + torch.randn_like(mean) * (0.5 * logvar).exp() if sample else mean
        return self.decode(z), mean, logvar


def vae_loss(
    x: torch.Tensor,
    reconstruction: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    *,
    kl_weight: float,
    temporal_weight: float,
    gradient_weight: float = 0.0,
    free_bits: float = 0.0,
    decorrelation_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Use mean KL per element, optionally giving each channel a free allowance in nats."""
    for key, weight in (("kl_weight", kl_weight), ("temporal_weight", temporal_weight),
                        ("gradient_weight", gradient_weight), ("free_bits", free_bits),
                        ("decorrelation_weight", decorrelation_weight)):
        if type(weight) not in (float, int) or not math.isfinite(weight) or weight < 0:
            raise ValueError(f"{key} must be a finite nonnegative number.")
    if x.ndim != 5 or x.shape[2] < 2 or not x.numel() or x.shape != reconstruction.shape:
        raise ValueError("Video reconstruction requires matching [B, C, T, H, W] shapes with at least two frames.")
    if not mu.numel() or mu.shape != logvar.shape:
        raise ValueError("Posterior mean and log variance must have matching nonempty shapes.")
    pixel = F.l1_loss(reconstruction, x)
    temporal = F.l1_loss(reconstruction.diff(dim=2), x.diff(dim=2))
    if (free_bits or decorrelation_weight) and mu.ndim != 5:
        raise ValueError("Channel regularization requires posterior tensors [B, C, T, H, W].")
    terms = mu.square() + logvar.exp() - 1 - logvar
    kl = 0.5 * terms.mean()
    metrics = {"reconstruction": pixel.detach(), "kl": kl.detach(), "temporal": temporal.detach()}
    penalty = kl
    if free_bits:
        per_channel = 0.5 * terms.mean(dim=(0, 2, 3, 4))
        penalty = per_channel.clamp_min(free_bits).mean()
        metrics["free_fraction"] = (per_channel.detach() < free_bits).float().mean()
        metrics["kl_penalty"] = penalty.detach()
    total = pixel + temporal_weight * temporal + kl_weight * penalty
    if gradient_weight:
        if min(x.shape[-2:]) < 2:
            raise ValueError("Spatial gradient loss requires at least two rows and columns.")
        horizontal = F.l1_loss(reconstruction.diff(dim=4), x.diff(dim=4))
        vertical = F.l1_loss(reconstruction.diff(dim=3), x.diff(dim=3))
        gradient = 0.5 * (horizontal + vertical)
        total = total + gradient_weight * gradient
        metrics["gradient"] = gradient.detach()
    if decorrelation_weight:
        channels = mu.shape[1]
        if channels < 2:
            raise ValueError("decorrelation_weight requires at least two latent channels.")
        # One row per latent channel. Center and normalize over the entire minibatch grid.
        values = mu.transpose(0, 1).reshape(channels, -1)
        centered = values - values.mean(dim=1, keepdim=True)
        normalized = centered * centered.square().mean(dim=1, keepdim=True).clamp_min(1e-8).rsqrt()
        corr = (normalized @ normalized.T) / normalized.shape[1]
        offdiag = corr * (1 - torch.eye(channels, device=corr.device, dtype=corr.dtype))
        decorrelation = offdiag.square().sum() / (channels * (channels - 1))
        total = total + decorrelation_weight * decorrelation
        metrics["decorrelation"] = decorrelation.detach()
    return total, metrics
