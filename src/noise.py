from dataclasses import dataclass

import torch


EULER_STEP_SAMPLERS = ("uniform", "stratified")


def euler_timesteps(sampling_steps: int) -> tuple[float, ...]:
    """Return the input times for Euler updates from noise to clean latents."""
    if type(sampling_steps) is not int or sampling_steps < 1:
        raise ValueError("sampling_steps must be a positive integer.")
    step_size = 1.0 / sampling_steps
    return tuple(1.0 - step * step_size for step in range(sampling_steps))


@dataclass(frozen=True)
class SamplerAlignedNoise:
    probability: float
    context_frames: int
    prediction_frames: int
    sampling_steps: int

    def stratified_batch(
        self, num_clips: int, *, generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return shuffled step indices and selection flags for an effective batch."""
        if type(num_clips) is not int or num_clips < 1:
            raise ValueError("Stratified Euler sampling requires a positive number of clips.")
        device = generator.device if generator is not None else "cpu"
        selected = torch.rand(num_clips, device=device, generator=generator) < self.probability
        clip_order = torch.randperm(num_clips, device=device, generator=generator)
        step_order = torch.randperm(self.sampling_steps, device=device, generator=generator)
        selected_ordinals = selected[clip_order].cumsum(0) - 1
        indices = torch.empty_like(clip_order)
        # Only selected clips advance the cycle. Randomize which steps get an extra clip.
        indices[clip_order] = step_order[selected_ordinals.remainder(self.sampling_steps)]
        return indices, selected

    def apply(
        self, t: torch.Tensor, *, generator: torch.Generator | None = None,
        step_indices: torch.Tensor | None = None, selected: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Replace selected clips' window times and return the supervised-frame mask."""
        window_end = self.context_frames + self.prediction_frames
        if t.ndim != 2 or t.shape[1] < window_end or not t.is_floating_point():
            raise ValueError(f"Expected floating-point timesteps of shape [B, T] with T >= {window_end}.")

        random_device = t.device if generator is None else generator.device
        batch_size = t.shape[0]
        if selected is None:
            selected = torch.rand(batch_size, device=random_device, generator=generator) < self.probability
        elif selected.shape != (batch_size,) or selected.dtype != torch.bool:
            raise ValueError("Expected Euler selection flags as a boolean tensor of shape [B].")
        if step_indices is None:
            step_indices = torch.randint(self.sampling_steps, (batch_size,), device=random_device, generator=generator)
        elif step_indices.shape != (batch_size,) or step_indices.dtype != torch.long:
            raise ValueError("Expected Euler step indices as a long tensor of shape [B].")
        grid = torch.tensor(euler_timesteps(self.sampling_steps), device=step_indices.device, dtype=t.dtype)
        future_times = grid.index_select(0, step_indices).to(t.device).unsqueeze(1)
        selected = selected.to(t.device).unsqueeze(1)

        frames = torch.arange(t.shape[1], device=t.device)
        context = frames < self.context_frames
        future = (frames >= self.context_frames) & (frames < window_end)

        aligned_t = torch.where(selected & context, 0.0, t)
        aligned_t = torch.where(selected & future, future_times, aligned_t)
        return aligned_t, ~selected | future


def build_sampler_aligned_noise(
    probability: float, options: dict | None, num_frames: int,
) -> SamplerAlignedNoise | None:
    """Match the training noise window to the configured benchmark sampler."""
    if isinstance(probability, bool) or not isinstance(probability, (int, float)) or not 0.0 <= probability <= 1.0:
        raise ValueError("train.df_sampler_match_prob must be a number between 0 and 1.")
    if probability == 0.0:
        return None

    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError("benchmark must be a YAML mapping for sampler-aligned noise.")

    window = {}
    for key, default in (("context_frames", 4), ("prediction_frames", 8), ("sampling_steps", 8)):
        value = options.get(key, default)
        if type(value) is not int or value < 1:
            raise ValueError(f"benchmark.{key} must be a positive integer for sampler-aligned noise.")
        window[key] = value

    if window["context_frames"] + window["prediction_frames"] > num_frames:
        raise ValueError("Sampler-aligned noise requires benchmark.context_frames + benchmark.prediction_frames "
                         "to fit within model.num_frames.")
    return SamplerAlignedNoise(probability=float(probability), **window)
