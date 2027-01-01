"""Fixed-noise, sample-weighted validation for the student and EMA."""

from functools import partial
from itertools import islice

import torch

from src.core.runtime import all_reduce_sum
from src.data import ValidationSampler
from src.evaluation.validation import (
    data_replica_sum,
    evaluation_mode,
    validation_window,
)
from src.objectives.flow_matching import compute_loss, sample_df_timesteps
from src.training.ema import EMAModel


def _validation_draws(
    x0: torch.Tensor, sampler, start: int, ctx_aug_prob: float, max_ctx_noise: float, shared_clip_time: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep validation noise and timesteps tied to each case across batch sizes and replica counts."""
    if shared_clip_time and ctx_aug_prob:
        raise ValueError("A shared clip time requires full-clip flow matching without history augmentation.")
    cpu = torch.device("cpu")
    noise = torch.empty(x0.shape, device=cpu, dtype=x0.dtype)
    times = torch.empty((len(x0), 1 if shared_clip_time else x0.shape[2]), device=cpu)
    generator = torch.Generator(device=cpu)
    for i in range(len(x0)):
        pos = start + i
        generator.manual_seed(sampler.noise_seed(pos) if isinstance(sampler, ValidationSampler) else 2026 + pos)
        noise[i].normal_(generator=generator)
        times[i] = sample_df_timesteps(1, times.shape[1], cpu, ctx_aug_prob, max_ctx_noise, generator=generator)[0]
    return noise.to(x0.device), times.to(x0.device).expand(-1, x0.shape[2])


@torch.no_grad()
def evaluate_val_loss(
    model: torch.nn.Module,
    ema: EMAModel,
    val_loader,
    rt,
    ctx_aug_prob: float,
    max_ctx_noise: float,
    max_batches: int | None = None,
    *, unconditional: bool = False, shared_clip_time: bool = False,
) -> tuple[float, float | None]:
    with validation_window(val_loader, max_batches) as sampler, evaluation_mode(model):
        evaluate_ema = ema.ema_model is not None and rt.dist_strategy != "fsdp"
        inherited = ema.inherited_dropout() if evaluate_ema else None
        ema_unconditional = unconditional if inherited is None else inherited == 1.0

        total_loss = 0.0
        total_ema_loss = 0.0
        num_samples = 0
        # Only the unpadded samples contribute to the mean.
        local_sample_count = None
        if rt.is_dist:
            count = sampler.count if isinstance(sampler, ValidationSampler) else len(val_loader.dataset)
            local_sample_count = len(range(rt.data_rank, count, rt.data_world_size))

        for batch in islice(val_loader, max_batches):
            x0 = batch["latent"].to(rt.device, non_blocking=True)
            actions = batch["action"].to(rt.device, non_blocking=True)
            valid_samples = x0.shape[0]
            if local_sample_count is not None:
                valid_samples = min(valid_samples, local_sample_count - num_samples)

            noise, times = _validation_draws(x0, sampler, num_samples, ctx_aug_prob, max_ctx_noise, shared_clip_time)
            # Evaluation mode disables automatic dropout. Keep null-only models on their trained branch.
            mask = None
            if unconditional or ema_unconditional:
                mask = torch.ones((x0.shape[0], 1, 1), dtype=torch.bool, device=rt.device)
            loss = compute_loss(
                partial(model, action_drop_mask=mask) if unconditional else model,
                x0, actions, rt.dtype, ctx_aug_prob, max_ctx_noise, reduction="none",
                prepared_noise=(times, None), input_noise=noise,
            )
            total_loss += loss[:valid_samples].flatten(1).mean(1).sum().item()

            if evaluate_ema:
                ema_loss = compute_loss(
                    partial(ema.ema_model, action_drop_mask=mask) if ema_unconditional else ema.ema_model,
                    x0, actions, rt.dtype, ctx_aug_prob, max_ctx_noise, reduction="none",
                    prepared_noise=(times, None), input_noise=noise,
                )
                total_ema_loss += ema_loss[:valid_samples].flatten(1).mean(1).sum().item()

            num_samples += valid_samples

        if rt.is_dist:
            dtype = torch.float32 if rt.device_type == "xla" else torch.float64
            stats = torch.tensor([total_loss, total_ema_loss, num_samples], device=rt.device, dtype=dtype)
            total_loss, total_ema_loss, num_samples = data_replica_sum(stats, rt, reducer=all_reduce_sum).tolist()
    if num_samples == 0:
        raise ValueError("Validation selected no samples.")
    return total_loss / num_samples, total_ema_loss / num_samples if evaluate_ema else None
