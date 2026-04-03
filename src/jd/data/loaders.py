from __future__ import annotations

from pathlib import Path

from jd.utils.deps import require_module, require_torch


SUPPORTED_SAMPLE_SUFFIXES = {".pt", ".pth", ".npy", ".png", ".jpg", ".jpeg", ".mp4", ".mov", ".avi", ".webm", ".mkv"}


def resolve_sample_path(path: Path) -> Path:
    if path.is_file():
        return path
    candidates = sorted(
        sample
        for sample in path.rglob("*")
        if sample.is_file() and sample.suffix.lower() in SUPPORTED_SAMPLE_SUFFIXES
    )
    if not candidates:
        suffixes = ", ".join(sorted(SUPPORTED_SAMPLE_SUFFIXES))
        raise FileNotFoundError(f"no supported sample files found under {path} (wanted: {suffixes})")
    return candidates[0]


def _load_video_tensor(path: Path, image_size: int | None = None, num_frames: int | None = None):
    torch = require_torch()
    imageio = require_module("imageio", "pip install imageio imageio-ffmpeg")
    np = require_module("numpy", "pip install numpy")
    functional = require_module("torch.nn.functional", "pip install torch")

    reader = imageio.get_reader(str(path), format="ffmpeg")
    try:
        frame_total = None
        try:
            frame_total = int(reader.count_frames())
        except Exception:
            frame_total = None

        if frame_total is None or frame_total <= 0:
            frames = [frame for frame in reader]
        else:
            target_count = max(1, min(frame_total, int(num_frames))) if num_frames is not None else frame_total
            if target_count >= frame_total:
                indices = list(range(frame_total))
            else:
                indices = np.linspace(0, frame_total - 1, num=target_count)
                indices = sorted({int(round(index)) for index in indices.tolist()})
            frames = [reader.get_data(index) for index in indices]
    finally:
        reader.close()

    if not frames:
        raise ValueError(f"video {path} did not yield any frames")

    frame_tensors = []
    for frame in frames:
        frame_array = np.asarray(frame)
        if frame_array.ndim == 2:
            frame_array = np.repeat(frame_array[..., None], 3, axis=2)
        if frame_array.ndim != 3:
            raise ValueError(f"expected HWC video frame, got shape {tuple(frame_array.shape)} from {path}")
        if frame_array.shape[2] == 1:
            frame_array = np.repeat(frame_array, 3, axis=2)
        if frame_array.shape[2] > 3:
            frame_array = frame_array[:, :, :3]
        frame_tensor = torch.from_numpy(np.ascontiguousarray(frame_array)).permute(2, 0, 1).float() / 255.0
        frame_tensors.append(frame_tensor)

    tensor = torch.stack(frame_tensors, dim=0)
    if image_size is not None:
        tensor = functional.interpolate(
            tensor,
            size=(int(image_size), int(image_size)),
            mode="bilinear",
            align_corners=False,
        )
    return tensor.unsqueeze(0)


def load_sample_tensor(path: Path, image_size: int | None = None, num_frames: int | None = None):
    torch = require_torch()
    suffix = path.suffix.lower()

    if suffix in {".pt", ".pth"}:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        tensor = payload["tensor"] if isinstance(payload, dict) and "tensor" in payload else payload
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{path} did not contain a tensor payload")
    elif suffix == ".npy":
        np = require_module("numpy", "pip install numpy")
        tensor = torch.from_numpy(np.load(path))
    elif suffix in {".png", ".jpg", ".jpeg"}:
        pil_image = require_module("PIL.Image", "pip install pillow")
        image = pil_image.open(path).convert("RGB")
        if image_size is not None:
            image = image.resize((image_size, image_size))
        width, height = image.size
        pixels = torch.tensor(list(image.getdata()), dtype=torch.float32)
        tensor = pixels.reshape(height, width, 3).permute(2, 0, 1) / 255.0
    elif suffix in {".mp4", ".mov", ".avi", ".webm", ".mkv"}:
        return _load_video_tensor(path, image_size=image_size, num_frames=num_frames)
    else:
        raise ValueError(f"unsupported sample suffix: {suffix}")

    tensor = tensor.float()
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim not in {4, 5}:
        raise ValueError(f"expected 3D, 4D, or 5D tensor input, got shape {tuple(tensor.shape)}")
    return tensor
