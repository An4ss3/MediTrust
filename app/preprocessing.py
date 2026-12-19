"""Image decoding and preparation for the ONNX input contract (RGB, 64 x 64, uint8 -> float32 NCHW in [0, 1]).

Everything happens in memory: the bytes received from the browser are decoded with Pillow, converted to RGB and
resized to 64 x 64. Nothing is written to disk and EXIF metadata is ignored. The resize to 224 and the ImageNet
normalisation are inside the ONNX graph and are never applied here.

The "input quality" checks below are **heuristics**. They are not an out-of-distribution detector: the model always
returns one of the nine PathMNIST classes, whatever the image.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, UnidentifiedImageError

from app.errors import InputError

IMG = 64
MAX_BYTES = 10 * 1024 * 1024            # same limit as the Gradio launch setting
MAX_PIXELS = 40_000_000                 # refuse larger images before decoding (decompression bombs)
MAX_SIDE = 8192
ALLOWED_FORMATS = {"PNG", "JPEG", "TIFF", "BMP", "WEBP"}
RESAMPLE = Image.Resampling.BICUBIC      # documented choice; PathMNIST's own resize method is not documented

# Heuristic thresholds (interface settings, not scientific parameters; they never change a prediction)
ASPECT_WARN = 1.25
UPSCALE_WARN = IMG
DOWNSCALE_WARN = 1024
GRAY_CHANNEL_SPREAD = 6.0                # mean |R-G|, |G-B| in grey levels
LOW_SATURATION = 0.08
UNIFORM_STD = 4.0


@dataclass
class PreparedImage:
    array: np.ndarray                    # uint8, 64 x 64 x 3, RGB
    source_format: str
    source_mode: str
    source_size: tuple[int, int]
    resized: bool
    warnings: list[dict] = field(default_factory=list)


def _warn(code: str, text: str) -> dict:
    return {"code": code, "text": text}


def decode(data: bytes) -> Image.Image:
    """Decode bytes into a Pillow image after format and size checks. Raises InputError with a user message."""
    if not data:
        raise InputError("The file is empty.")
    if len(data) > MAX_BYTES:
        raise InputError(f"The file is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    try:
        img = Image.open(io.BytesIO(data))           # lazy: reads the header only
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise InputError("The file is not a readable image.", type(e).__name__) from None
    fmt = (img.format or "").upper()
    if fmt not in ALLOWED_FORMATS:
        raise InputError(f"Unsupported format {fmt or 'unknown'}. Use PNG, JPEG, TIFF, BMP or WebP.")
    w, h = img.size
    if w < 1 or h < 1 or w > MAX_SIDE or h > MAX_SIDE or w * h > MAX_PIXELS:
        raise InputError(f"Unsupported dimensions {w} x {h} px.")
    try:
        img.load()
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        raise InputError("The image is corrupted or truncated.", type(e).__name__) from None
    if getattr(img, "n_frames", 1) > 1:
        img.seek(0)
    return img


def to_rgb(img: Image.Image) -> tuple[Image.Image, list[dict]]:
    """Convert any Pillow mode to RGB. Transparency is flattened on white; grey levels are replicated."""
    warnings, mode = [], img.mode
    if mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        if rgba.getextrema()[3][0] < 255:
            warnings.append(_warn("alpha", "Transparency was flattened on a white background."))
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, rgba).convert("RGB")
    elif mode in ("L", "1", "I", "I;16", "I;16B", "I;16L", "F"):
        if mode in ("I", "I;16", "I;16B", "I;16L", "F"):
            a = np.asarray(img, dtype=np.float64)
            lo, hi = float(a.min()), float(a.max())
            a = np.zeros_like(a) if hi == lo else (a - lo) / (hi - lo) * 255.0
            img = Image.fromarray(a.round().astype(np.uint8), "L")
        img = img.convert("RGB")
        warnings.append(_warn("grayscale", "Greyscale image: PathMNIST images are H&E colour images, so this input is "
                                           "probably outside the training distribution."))
    elif mode != "RGB":
        img = img.convert("RGB")
    return img, warnings


def quality_warnings(arr: np.ndarray, size: tuple[int, int]) -> list[dict]:
    """Transparent heuristics on the 64 x 64 RGB array and the original size. Not an OOD detector."""
    out = []
    w, h = size
    if max(w, h) / min(w, h) > ASPECT_WARN:
        out.append(_warn("aspect", f"Non-square image ({w} x {h} px): it was resized to 64 x 64 without cropping, "
                                   "which distorts the tissue."))
    if min(w, h) < UPSCALE_WARN:
        out.append(_warn("upscaled", f"Small image ({w} x {h} px): it was enlarged to 64 x 64."))
    if max(w, h) > DOWNSCALE_WARN:
        out.append(_warn("downscaled", f"Large image ({w} x {h} px): strong reduction to 64 x 64. PathMNIST patches "
                                       "cover about 0.5 mm of tissue; a whole slide or a photograph is not comparable."))
    a = arr.astype(np.float64)
    spread = (np.abs(a[..., 0] - a[..., 1]).mean() + np.abs(a[..., 1] - a[..., 2]).mean()) / 2
    mx, mn = a.max(-1), a.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-9), 0.0).mean()
    if spread < GRAY_CHANNEL_SPREAD or sat < LOW_SATURATION:
        out.append(_warn("low_colour", "Very low colour saturation: unusual for H&E-stained tissue."))
    if a.std() < UNIFORM_STD:
        out.append(_warn("uniform", "Almost uniform image: there may be no tissue to classify."))
    return out


def prepare_bytes(data: bytes) -> PreparedImage:
    img = decode(data)
    fmt, mode, size = (img.format or "").upper(), img.mode, img.size
    rgb, warnings = to_rgb(img)
    resized = rgb.size != (IMG, IMG)
    if resized:
        rgb = rgb.resize((IMG, IMG), RESAMPLE)
    arr = np.asarray(rgb, dtype=np.uint8).copy()
    if arr.shape != (IMG, IMG, 3):
        raise InputError("The image could not be converted to 64 x 64 RGB.", str(arr.shape))
    seen = {w["code"] for w in warnings}
    warnings += [w for w in quality_warnings(arr, size) if not (w["code"] == "low_colour" and "grayscale" in seen)]
    return PreparedImage(arr, fmt, mode, size, resized, warnings)


def prepare_array(arr: np.ndarray) -> PreparedImage:
    """A dataset image (uint8 64 x 64 x 3): used as is, no conversion and no resize."""
    a = np.asarray(arr)
    if a.dtype != np.uint8 or a.shape != (IMG, IMG, 3):
        raise InputError("Dataset image with an unexpected layout.", f"{a.dtype} {a.shape}")
    return PreparedImage(a.copy(), "PathMNIST", "RGB", (IMG, IMG), False, [])


def png_data_url(arr: np.ndarray) -> str:
    import base64

    buf = io.BytesIO()
    Image.fromarray(np.asarray(arr, dtype=np.uint8)).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
