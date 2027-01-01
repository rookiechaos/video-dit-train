"""Single-device video VAE training and deterministic reconstruction validation."""

import copy
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import Dataset

from src.video_vae import VideoVAE, vae_loss


def best_vae_path(run: Path, ema_decay: float | None) -> Path:
    """Locate the selected VAE export independently of the DiT model's own EMA."""
    directory = run / "vae"
    if ema_decay is not None:
        if type(ema_decay) is not float or not 0 < ema_decay < 1:
            raise ValueError("Expected a VAE EMA decay strictly between zero and one.")
        directory = directory / f"ema_{ema_decay}"
    return directory / "best.pt"


def validate_vae_settings(settings: dict) -> dict:
    """Return validated settings with the defaults used by older VAE checkpoints."""
    if not isinstance(settings, dict):
        raise ValueError("Expected a VAE settings dictionary.")
    settings = {"spatial_compression": 8, "temporal_compression": 2, "gradient_weight": 0.0,
                "val_batches": None, **settings}
    integers = {"channels", "latent_channels", "batch_size", "max_steps", "val_every", "val_batches", "seed"}
    integers.update({"init_reference_latent_channels", "perceptual_frames"} & settings.keys())
    weights = {"lr", "kl_weight", "temporal_weight", "gradient_weight"}
    weights.update({"free_bits", "decorrelation_weight", "perceptual_weight"} & settings.keys())
    expected = integers | weights | {"spatial_compression", "temporal_compression"}
    if "alexnet_weights" in settings or settings.get("perceptual_weight"):
        expected.add("alexnet_weights")
        if not isinstance(settings.get("alexnet_weights"), str) or not settings["alexnet_weights"].strip():
            raise ValueError("VAE perceptual loss requires a local alexnet_weights path.")
    if "lr_schedule" in settings:
        expected.add("lr_schedule")
    if "ema_decays" in settings:
        expected.add("ema_decays")
        rates = settings["ema_decays"]
        if (not isinstance(rates, list) or not rates
                or any(type(d) is not float or not 0.0 < d < 1.0 for d in rates)
                or len(set(rates)) != len(rates)):
            raise ValueError("VAE ema_decays must be a nonempty list of unique rates strictly between 0 and 1.")
    if settings.keys() != expected:
        raise ValueError(f"Expected VAE settings {sorted(expected)}.")
    factor = settings["spatial_compression"]
    if type(factor) is not int or factor not in (4, 8):
        raise ValueError("VAE spatial_compression must be 4 or 8.")
    if type(settings["temporal_compression"]) is not int or settings["temporal_compression"] not in (1, 2):
        raise ValueError("VAE temporal_compression must be 1 or 2.")
    for key in integers:
        if key == "val_batches" and settings[key] is None:
            continue
        if type(settings[key]) is not int or settings[key] < (0 if key == "seed" else 1):
            raise ValueError(f"Invalid VAE {key}.")
    if settings["seed"] >= 2**64:
        raise ValueError("VAE seed must fit an unsigned 64-bit integer.")
    for key in weights:
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (key == "lr" and not value):
            raise ValueError(f"Invalid VAE {key}.")
    if settings.get("decorrelation_weight") and settings["latent_channels"] < 2:
        raise ValueError("VAE decorrelation_weight requires at least two latent channels.")
    if "lr_schedule" in settings:
        schedule = settings["lr_schedule"]
        if (not isinstance(schedule, dict) or schedule.keys() != {"type", "start_step", "end_step", "min_lr"}
                or schedule["type"] != "cosine" or type(schedule["start_step"]) is not int
                or type(schedule["end_step"]) is not int or not 0 <= schedule["start_step"] < schedule["end_step"]
                or type(schedule["min_lr"]) not in (float, int) or not 0 <= schedule["min_lr"] < settings["lr"]):
            raise ValueError("VAE lr_schedule requires cosine, 0 <= start_step < end_step and 0 <= min_lr < lr.")
    return settings


def vae_learning_rate(settings: dict, step: int) -> float:
    """Rate for this update, indexed by absolute training step and independent of max_steps."""
    rate = settings["lr"]
    schedule = settings.get("lr_schedule")
    if schedule is None or step <= schedule["start_step"]:
        return rate
    if step >= schedule["end_step"]:
        return schedule["min_lr"]
    progress = (step - schedule["start_step"]) / (schedule["end_step"] - schedule["start_step"])
    return schedule["min_lr"] + (rate - schedule["min_lr"]) * (1.0 + math.cos(math.pi * progress)) / 2


def _check_resume(previous: dict, requested: dict, step: int) -> None:
    """A new decay tail may branch from a constant run only after its completed prefix."""
    expected = {**previous, "max_steps": requested["max_steps"]}
    if "ema_decays" not in previous and "ema_decays" in requested:
        if requested["max_steps"] <= step:
            raise ValueError("Enabling VAE ema_decays requires further training.")
        expected["ema_decays"] = requested["ema_decays"]
    if expected.get("ema_decays") != requested.get("ema_decays"):
        raise ValueError("Cannot remove or modify VAE ema_decays on resume.")
    if "lr_schedule" not in previous and "lr_schedule" in requested:
        if requested["lr_schedule"]["start_step"] < step or requested["max_steps"] <= step:
            raise ValueError("A new VAE lr_schedule must preserve the completed steps and allow further training.")
        expected["lr_schedule"] = requested["lr_schedule"]
    if requested != expected or requested["max_steps"] < previous["max_steps"]:
        raise ValueError("VAE resume only allows increasing max_steps or adding future cosine decay or EMA.")


def _validate_record(state: dict, source_sha256: str | None) -> dict:
    if not isinstance(state, dict) or state.get("format") != "video-vae-v1":
        raise ValueError("Expected a video VAE checkpoint.")
    settings = validate_vae_settings(state.get("settings"))
    digest = state.get("source_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Invalid VAE source digest.")
    if source_sha256 is not None and digest != source_sha256:
        raise ValueError("The VAE checkpoint belongs to a different source dataset.")
    if (type(state.get("step")) is not int or not 1 <= state["step"] <= state["settings"]["max_steps"]
            or type(state.get("score")) not in (int, float) or not math.isfinite(state["score"]) or state["score"] < 0):
        raise ValueError("Invalid VAE checkpoint step or validation score.")
    if "ema_decay" in state or "ema_start_step" in state:
        if (state.get("ema_decay") not in settings.get("ema_decays", ())
                or type(state.get("ema_start_step")) is not int
                or not 0 <= state["ema_start_step"] < state["step"]):
            raise ValueError("Invalid VAE EMA checkpoint metadata.")
    if not isinstance(state.get("model"), dict) or not state["model"] or any(
        not torch.is_tensor(t) or t.dtype != torch.float32 or not torch.isfinite(t).all() for t in state["model"].values()
    ):
        raise ValueError("Expected finite FP32 video VAE weights.")
    return settings


def _model(settings: dict) -> VideoVAE:
    return VideoVAE(
        channels=settings["channels"], latent_channels=settings["latent_channels"],
        spatial_compression=settings.get("spatial_compression", 8),
        temporal_compression=settings.get("temporal_compression", 2),
    ).float()


def _initial_model(settings: dict) -> VideoVAE:
    """Pair shared initial weights and the CPU sampling stream across bottleneck widths."""
    reference_width = settings.get("init_reference_latent_channels", settings["latent_channels"])
    if reference_width == settings["latent_channels"]:
        return _model(settings)
    reference = _model({**settings, "latent_channels": reference_width}).state_dict()
    # Extra parameter draws must not shift the reference run's CPU batch indices.
    with torch.random.fork_rng(devices=[]):
        model = _model(settings)
    model.load_state_dict({
        key: reference[key] if reference[key].shape == value.shape else value
        for key, value in model.state_dict().items()
    })
    return model


def load_vae(path: Path, *, device: torch.device, source_sha256: str | None = None) -> tuple[VideoVAE, dict]:
    """Restore a frozen encoder and decoder from a local checkpoint."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    _validate_record(state, source_sha256)
    model = _model(state["settings"])
    model.load_state_dict(state["model"])
    return model.requires_grad_(False).eval().to(device), state


def _save(path: Path, state: dict) -> None:
    with TemporaryDirectory(dir=path.parent, prefix=".vae-") as tmp:
        staged = Path(tmp) / path.name
        torch.save(state, staged)
        staged.replace(path)


def _batch(dataset: Dataset, indices: list[int], device: torch.device) -> torch.Tensor:
    rgb = torch.stack([dataset[index] for index in indices])
    if rgb.dtype != torch.uint8:
        raise ValueError("The VAE dataset must return uint8 RGB clips.")
    return rgb.to(device=device, dtype=torch.float32).div_(127.5).sub_(1.0)


def _validation_indices(val: Dataset, settings: dict) -> list[int]:
    limit = settings.get("val_batches")
    count = len(val) if limit is None else min(len(val), settings["batch_size"] * limit)
    return [i * len(val) // count for i in range(count)]


def _validation_protocol(val: Dataset, settings: dict, source_sha256: str) -> dict:
    """Identify selected clips by their ordered indices in the content-pinned RGB manifest."""
    indices = _validation_indices(val, settings)
    cases = json.dumps([source_sha256, "val", indices], separators=(",", ":")).encode()
    return {
        "selection": "evenly-spaced-v1", "split_size": len(val), "count": len(indices),
        "cases_sha256": hashlib.sha256(cases).hexdigest(),
        "score": "posterior-mean-rgb-l1-plus-temporal-l1-v1", "temporal_weight": settings["temporal_weight"],
    }


@torch.no_grad()
def _validate(model: VideoVAE, val: Dataset, settings: dict, device: torch.device) -> tuple[float, float]:
    """Cover the full split evenly, weighting a partial final batch by its sample count."""
    batch_size = settings["batch_size"]
    indices = _validation_indices(val, settings)
    count = len(indices)
    sums = torch.zeros(2, device=device)
    was_training = model.training
    model.eval()
    for start in range(0, count, batch_size):
        x = _batch(val, indices[start:start + batch_size], device)
        _, metrics = vae_loss(x, *model(x, sample=False), kl_weight=0.0, temporal_weight=settings["temporal_weight"])
        sums += x.shape[0] * torch.stack((metrics["reconstruction"], metrics["temporal"]))
    model.train(was_training)
    reconstruction, temporal = (sums / count).tolist()
    return reconstruction, temporal


def _validation_score(model, val, settings, device, step):
    reconstruction, temporal = _validate(model, val, settings, device)
    score = reconstruction + settings["temporal_weight"] * temporal
    if not math.isfinite(score) or score < 0:
        raise ValueError(f"Invalid VAE validation score at step {step}.")
    return score, reconstruction, temporal


def _snapshot(model, val, settings, device, source_sha256, step, protocol):
    score, reconstruction, temporal = _validation_score(model, val, settings, device, step)
    record = {
        "format": "video-vae-v1", "source_sha256": source_sha256, "settings": settings, "step": step,
        "validation": protocol, "score": score,
        "model": {k: t.to("cpu", copy=True) for k, t in model.state_dict().items()},
    }
    _validate_record(record, source_sha256)
    return record, reconstruction, temporal


def _migrate_validation(saved, model, val, device, protocol):
    """Re-rank all retained legacy candidates before comparing any new scores."""
    tracks = [(saved, saved["best"])]
    tracks.extend((pair["latest"], pair["best"]) for pair in saved.get("ema", {}).values())
    records = [record for pair in tracks for record in pair]
    if all(record.get("validation") == protocol for record in records):
        return False
    if any("validation" in record for record in records):
        raise ValueError("VAE validation protocol changed or is inconsistent across checkpoints.")

    # Old checkpoints have no reliable way to distinguish prefix and spaced validation.
    # Reuse the online model as scratch, before restoring the training RNG streams.
    for latest, best in tracks:
        for record in (best, latest):
            if "validation" in record:  # EMA latest and best may share one record.
                continue
            model.load_state_dict(record["model"])
            score, _, _ = _validation_score(model, val, record["settings"], device, record["step"])
            record.update(score=score, validation=protocol)
        if latest["score"] < best["score"]:
            best.update(step=latest["step"], score=latest["score"], model=latest["model"])
    model.load_state_dict(saved["model"])
    return True


def _select_best(best, record):
    if best is None or record["score"] < best["score"]:
        return record
    # Publish the extended schedule only once a new training checkpoint commits it.
    if best["settings"] != record["settings"]:
        return {**best, "settings": record["settings"]}
    return best


class _VAEShadow:
    """A frozen FP32 copy of the encoder and decoder, updated after each AdamW step."""

    def __init__(self, model, decay, start, source, saved):
        self.model = copy.deepcopy(model).requires_grad_(False).eval()
        self.decay = decay
        self.name = f"ema_{decay}"
        self.start = start
        self.best = None
        if saved is None:
            return
        pair = saved["ema"][self.name]
        if not isinstance(pair, dict) or set(pair) != {"latest", "best"}:
            raise ValueError("Invalid VAE EMA checkpoint pair.")
        current, best = pair["latest"], pair["best"]
        previous = validate_vae_settings(saved["settings"])
        for state in (current, best):
            if _validate_record(state, source) != previous or state.get("ema_decay") != decay:
                raise ValueError("Invalid VAE EMA checkpoint metadata.")
        if (current["step"] != start or best["step"] > start or best["score"] > current["score"]
                or current["ema_start_step"] != best["ema_start_step"]):
            raise ValueError("Incompatible VAE EMA checkpoint history.")
        self.start = current["ema_start_step"]
        self.model.load_state_dict(current["model"])
        self.best = best

    @torch.no_grad()
    def update(self, model):
        # This VAE uses GroupNorm and has no running-statistic buffers.
        for shadow, online in zip(self.model.parameters(), model.parameters(), strict=True):
            shadow.lerp_(online, 1.0 - self.decay)

    def evaluate(self, val, settings, device, source, step, protocol):
        record, _, _ = _snapshot(self.model, val, settings, device, source, step, protocol)
        record.update(ema_decay=self.decay, ema_start_step=self.start)
        self.best = _select_best(self.best, record)
        return {"latest": record, "best": self.best}


def _publish_ema(directory, pairs):
    for name, pair in pairs.items():
        target = directory / name
        target.mkdir(exist_ok=True)
        for kind in ("latest", "best"):
            _save(target / f"{kind}.pt", pair[kind])


def fit_vae(
    train: Dataset, val: Dataset, *, settings: dict, directory: Path, source_sha256: str,
    device: torch.device, resume: bool = False,
) -> Path:
    """Fit from scratch or continue the last validation checkpoint on the same device type."""
    requested = validate_vae_settings(settings)
    if not isinstance(source_sha256, str) or not re.fullmatch("[0-9a-f]{64}", source_sha256):
        raise ValueError("Invalid VAE source digest.")
    if not len(train) or not len(val):
        raise ValueError("VAE training requires nonempty train and validation splits.")
    protocol = _validation_protocol(val, settings, source_sha256)
    latest_path, best_path = directory / "latest.pt", directory / "best.pt"
    if not resume:
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            raise ValueError(f"Choose an empty VAE directory or resume the existing run in {directory}.")

    torch.manual_seed(settings["seed"])
    model = _initial_model(settings).to(device)
    perceptual = None
    if requested.get("perceptual_weight"):
        from src.vae_perceptual import PerceptualLoss

        perceptual = PerceptualLoss(
            requested["alexnet_weights"], device, requested["seed"], requested.get("perceptual_frames", 4),
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"])
    accelerator = None if device.type == "cpu" else getattr(torch, device.type)
    start, best, saved_ema = 0, None, None
    decays = requested.get("ema_decays", [])
    if resume:
        saved = torch.load(latest_path, map_location="cpu", weights_only=True)
        previous = _validate_record(saved, source_sha256)
        best = saved.get("best")
        if (_validate_record(best, source_sha256) != previous
                or "ema_decay" in saved or "ema_decay" in best):
            raise ValueError("VAE best and latest checkpoints disagree on settings.")
        _check_resume(previous, requested, saved["step"])
        if perceptual is not None and saved.get("perceptual_sha256") != perceptual.digest:
            raise ValueError("VAE perceptual weights changed since the checkpoint.")
        if "ema_decays" in previous or "ema" in saved:
            if (not isinstance(saved.get("ema"), dict) or "ema_decays" not in previous
                    or set(saved["ema"]) != {f"ema_{d}" for d in decays}):
                raise ValueError("Missing or incompatible VAE EMA states.")
            saved_ema = saved
        if saved.get("device") != device.type or best["step"] > saved["step"] or best["score"] > saved["score"]:
            raise ValueError("Incompatible VAE device or invalid best checkpoint.")
        start = saved["step"]
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if any(group["lr"] != vae_learning_rate(previous, start) for group in optimizer.param_groups):
            raise ValueError("Saved VAE optimizer rate differs from its learning rate schedule.")
    shadows = [_VAEShadow(model, d, start, source_sha256, saved_ema) for d in decays]
    if resume:
        migrated = _migrate_validation(saved, model, val, device, protocol)
        torch.set_rng_state(saved["cpu_rng"])
        if accelerator is not None:
            accelerator.set_rng_state(saved["device_rng"], device)
        # The raw latest.pt is authoritative if publication of any exported model was interrupted.
        if migrated:
            _save(latest_path, saved)
            print("[VAE] Re-scored retained latest and best checkpoints under the current validation protocol.")
        _save(best_path, best)
        if saved_ema is not None:
            _publish_ema(directory, saved_ema["ema"])
        del saved, saved_ema

    for step in range(start + 1, settings["max_steps"] + 1):
        lr = vae_learning_rate(requested, step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        indices = torch.randint(len(train), (settings["batch_size"],), device="cpu").tolist()
        x = _batch(train, indices, device)
        optimizer.zero_grad(set_to_none=True)
        # A fixed warmup keeps the same KL schedule when extending max_steps.
        beta = settings["kl_weight"] * min(step / 500, 1.0)
        reconstruction, mu, logvar = model(x)
        loss, metrics = vae_loss(
            x, reconstruction, mu, logvar, kl_weight=beta, temporal_weight=settings["temporal_weight"],
            gradient_weight=requested["gradient_weight"],
            free_bits=requested.get("free_bits", 0.0),
            decorrelation_weight=requested.get("decorrelation_weight", 0.0),
        )
        if perceptual is not None:
            distance = perceptual(x, reconstruction, step)
            loss = loss + requested["perceptual_weight"] * distance
            metrics["lpips"] = distance.detach()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not (torch.isfinite(loss.detach()) & torch.isfinite(norm)).item():
            raise ValueError(f"Nonfinite VAE loss or gradient at step {step}.")
        optimizer.step()
        for shadow in shadows:
            shadow.update(model)
        validate = step % settings["val_every"] == 0 or step == settings["max_steps"]
        if step == 1 or step % 50 == 0 or validate:
            message = f"[VAE] step={step} loss={loss.item():.6f} kl={metrics['kl'].item():.6f}"
            for key in ("gradient", "free_fraction", "kl_penalty", "decorrelation", "lpips"):
                if key in metrics:
                    message += f" {key}={metrics[key].item():.6f}"
            print(f"{message} lr={lr:.12g}")
        if not validate:
            continue
        record, reconstruction, temporal = _snapshot(model, val, settings, device, source_sha256, step, protocol)
        previous_best = best
        best = _select_best(best, record)
        pairs = {s.name: s.evaluate(val, settings, device, source_sha256, step, protocol) for s in shadows}
        _save(latest_path, {
            **record, "best": best, "optimizer": optimizer.state_dict(), "device": device.type,
            **({"perceptual_sha256": perceptual.digest} if perceptual is not None else {}),
            "cpu_rng": torch.get_rng_state(), "device_rng": accelerator.get_rng_state(device) if accelerator else None,
            **({"ema": pairs} if pairs else {}),
        })
        if best is not previous_best:
            _save(best_path, best)
        _publish_ema(directory, pairs)
        for name, pair in pairs.items():
            print(f"[VAE EMA] {name} step={step} score={pair['latest']['score']:.9f} best_step={pair['best']['step']}")
        print(f"[VAE] val_reconstruction={reconstruction:.6f} val_temporal={temporal:.6f} best_step={best['step']}")
    return best_path
