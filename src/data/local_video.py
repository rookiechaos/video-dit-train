"""Stream local video clips and write generated RGB samples without pretrained models."""

import hashlib
import os
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def _pyav():
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("Local video I/O needs PyAV. Install it with pip install 'av>=14'.") from exc
    return av


def build_manifest(root: Path, *, seed: int, val_ratio: float, test_ratio: float) -> dict:
    """Assign each unique source to one split before any temporal windows are extracted."""
    if type(seed) is not int:
        raise ValueError("seed must be an integer.")
    if (any(type(r) not in (float, int) or not 0 < r < 1 for r in (val_ratio, test_ratio))
            or val_ratio + test_ratio >= 1):
        raise ValueError("val_ratio and test_ratio must be positive and sum to less than 1.")
    if not root.is_dir():
        raise ValueError(f"Expected a directory of local videos at {root}.")
    paths = sorted(
        path for path in root.rglob("*")
        if path.suffix.lower() in (".mp4", ".mov") and not path.name.startswith("._") and path.is_file()
    )
    sources = {}
    for path in paths:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        relative = path.relative_to(root).as_posix()
        if digest in sources:
            sources[digest]["duplicates"].append(relative)
            continue
        sources[digest] = {"path": relative, "episode_index": len(sources), "sha256": digest, "duplicates": []}

    n_val = max(1, int(len(sources) * val_ratio))
    n_test = max(1, int(len(sources) * test_ratio))
    if len(sources) <= n_val + n_test:
        raise ValueError("Need at least three unique MP4/MOV sources for nonempty train, val and test splits.")

    # Keep membership independent of filesystem traversal order and source filenames.
    ordered = sorted(sources, key=lambda digest: hashlib.sha256(f"{seed}:{digest}".encode()).digest())
    validation = set(ordered[:n_val])
    test = set(ordered[n_val:n_val + n_test])
    splits = {"train": [], "val": [], "test": []}
    for digest, entry in sources.items():
        split = "val" if digest in validation else "test" if digest in test else "train"
        splits[split].append(entry)
    return {"seed": seed, "val_ratio": val_ratio, "test_ratio": test_ratio, "splits": splits}


def _square_rgb(frame, size: int, resize: str) -> torch.Tensor:
    """Preserve the stored aspect ratio while padding or cropping to a square."""
    edge = max if resize == "pad" else min
    scale = size / edge(frame.width, frame.height)
    width, height = max(1, round(frame.width * scale)), max(1, round(frame.height * scale))
    image = frame.to_ndarray(width=width, height=height, format="rgb24", interpolation="AREA")
    if resize == "pad":
        top, left = (size - height) // 2, (size - width) // 2
        result = torch.zeros(3, size, size, dtype=torch.uint8)
        result[:, top:top + height, left:left + width] = torch.from_numpy(image).permute(2, 0, 1)
        return result
    top, left = (height - size) // 2, (width - size) // 2
    return torch.from_numpy(image[top:top + size, left:left + size]).permute(2, 0, 1).contiguous()


def iter_clips(
    path: Path, *, size: int, frames: int, fps: int, stride: int, max_clips: int, resize: str = "crop",
) -> Iterator[tuple[int, torch.Tensor]]:
    """Yield target-rate offsets and independent uint8 [3,T,H,W] clips with one window in memory."""
    if any(type(n) is not int or n <= 0 for n in (size, frames, fps, stride, max_clips)):
        raise ValueError("size, frames, fps, stride and max_clips must be positive integers.")
    if resize not in ("pad", "crop"):
        raise ValueError("Video resize must be pad or crop.")
    av = _pyav()
    window = deque(maxlen=frames)
    index = emitted = start = 0
    first = previous = None
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise ValueError(f"No video stream in {path}.")
            rate = container.streams.video[0].average_rate
            if rate and rate < fps:
                raise ValueError(f"{path} has {float(rate):g} FPS. Lower the target FPS of {fps} to avoid upsampling.")
            for frame in container.decode(video=0):
                if frame.pts is None or frame.time_base is None:
                    raise ValueError(f"Missing frame timestamps in {path}.")
                timestamp = frame.pts * frame.time_base
                if first is None:
                    first = timestamp
                if previous is not None and timestamp < previous:
                    raise ValueError(f"Out-of-order frame timestamps in {path}.")
                previous = timestamp
                # Use exact presentation times, including for variable-rate sources.
                position = (timestamp - first) * fps
                if position < index:
                    continue
                if position >= index + 1:
                    raise ValueError(f"Timestamp gap in {path} at {float(timestamp):g}s. Lower the target FPS.")
                if index >= start:
                    window.append(_square_rgb(frame, size, resize))
                index += 1
                if index == start + frames:
                    yield start, torch.stack(tuple(window), dim=1)
                    emitted += 1
                    if emitted >= max_clips:
                        return
                    start += stride
    except av.error.FFmpegError as exc:
        raise ValueError(f"Cannot decode video {path}: {exc}") from exc
    if not emitted:
        raise ValueError(f"{path} has only {index} sampled frames at {fps} FPS. Need at least {frames}.")


def write_video(path: Path, rgb: torch.Tensor, *, fps: int) -> None:
    """Publish a new H.264 MP4 from model pixels in [-1, 1], clamping any finite overshoot."""
    if path.suffix.lower() != ".mp4" or type(fps) is not int or fps < 1:
        raise ValueError("Expected an MP4 output path and a positive integer fps.")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}.")
    if (not torch.is_tensor(rgb) or not rgb.is_floating_point() or rgb.ndim != 4 or rgb.shape[0] != 3
            or min(rgb.shape) < 1 or rgb.shape[2] % 2 or rgb.shape[3] % 2):
        raise ValueError("Expected floating RGB [3,T,H,W] with even height and width.")
    rgb = rgb.detach().cpu().float()
    if not torch.isfinite(rgb).all():
        raise ValueError("Cannot export nonfinite video pixels.")
    av = _pyav()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".video-") as directory:
        staged = Path(directory) / "sample.mp4"
        with av.open(str(staged), mode="w") as output:
            stream = output.add_stream("libx264", rate=fps)
            stream.width, stream.height = rgb.shape[3], rgb.shape[2]
            stream.pix_fmt = "yuv420p"
            for image in rgb.unbind(dim=1):
                pixels = ((image.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).contiguous()
                output.mux(stream.encode(av.VideoFrame.from_ndarray(pixels.numpy(), format="rgb24")))
            output.mux(stream.encode())
        # Publish only a finalized file. A concurrent writer cannot be replaced.
        os.link(staged, path)
