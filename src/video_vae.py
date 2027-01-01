"""Compatibility imports for src.models.video_vae."""

from src.models.video_vae import VideoVAE, vae_loss
from src.models.video_vae import _SpatialResidual as _SpatialResidual

__all__ = ["VideoVAE", "vae_loss"]
