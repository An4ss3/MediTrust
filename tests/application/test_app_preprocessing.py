import io

import numpy as np
import pytest
from PIL import Image

from app.errors import InputError
from app.preprocessing import MAX_BYTES, prepare_array, prepare_bytes
from src.edge import to_input


def _bytes(img: Image.Image, fmt: str, **kw) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kw)
    return buf.getvalue()


def _tissue(w=64, h=64, seed=0) -> Image.Image:
    rng = np.random.default_rng(seed)
    a = np.stack([rng.integers(150, 255, (h, w)), rng.integers(40, 160, (h, w)), rng.integers(120, 230, (h, w))], -1)
    return Image.fromarray(a.astype(np.uint8), "RGB")


def codes(p):
    return {w["code"] for w in p.warnings}


@pytest.mark.parametrize("fmt", ["PNG", "BMP", "TIFF", "WEBP"])
def test_lossless_formats_keep_64x64_pixels(fmt):
    img = _tissue()
    kw = {"lossless": True} if fmt == "WEBP" else {}
    p = prepare_bytes(_bytes(img, fmt, **kw))
    assert p.array.dtype == np.uint8 and p.array.shape == (64, 64, 3)
    assert not p.resized
    np.testing.assert_array_equal(p.array, np.asarray(img))
    assert p.source_format == ("TIFF" if fmt == "TIFF" else fmt)


def test_jpeg_is_accepted():
    p = prepare_bytes(_bytes(_tissue(), "JPEG", quality=95))
    assert p.array.shape == (64, 64, 3) and p.source_format == "JPEG"


def test_onnx_contract_float32_nchw_unit_range():
    p = prepare_bytes(_bytes(_tissue(), "PNG"))
    x = to_input(p.array[None])
    assert x.dtype == np.float32 and x.shape == (1, 3, 64, 64)
    assert 0.0 <= x.min() and x.max() <= 1.0
    np.testing.assert_allclose(x[0, :, 3, 5], p.array[3, 5] / 255.0, atol=1e-7)


def test_rgba_is_flattened_on_white():
    a = np.zeros((64, 64, 4), np.uint8)
    a[..., 0] = 200
    a[:32, :, 3] = 255                    # top half opaque red, bottom half transparent
    p = prepare_bytes(_bytes(Image.fromarray(a, "RGBA"), "PNG"))
    assert "alpha" in codes(p)
    assert tuple(p.array[60, 10]) == (255, 255, 255)
    assert tuple(p.array[5, 10]) == (200, 0, 0)


def test_opaque_rgba_has_no_alpha_warning():
    a = np.asarray(_tissue().convert("RGBA")).copy()
    p = prepare_bytes(_bytes(Image.fromarray(a, "RGBA"), "PNG"))
    assert "alpha" not in codes(p)


def test_greyscale_is_replicated_with_one_warning():
    g = Image.fromarray(np.random.default_rng(1).integers(0, 255, (64, 64)).astype(np.uint8), "L")
    p = prepare_bytes(_bytes(g, "PNG"))
    assert "grayscale" in codes(p) and "low_colour" not in codes(p)
    assert (p.array[..., 0] == p.array[..., 1]).all() and (p.array[..., 1] == p.array[..., 2]).all()


def test_16_bit_greyscale_is_rescaled():
    a = (np.arange(64 * 64, dtype=np.uint16).reshape(64, 64) * 10)
    p = prepare_bytes(_bytes(Image.fromarray(a), "PNG"))
    assert p.array.shape == (64, 64, 3) and p.array.max() == 255 and p.array.min() == 0


def test_resize_and_size_warnings():
    p = prepare_bytes(_bytes(_tissue(420, 300), "PNG"))
    assert p.resized and p.source_size == (420, 300) and "aspect" in codes(p)
    p = prepare_bytes(_bytes(_tissue(32, 32), "PNG"))
    assert p.resized and "upscaled" in codes(p)
    p = prepare_bytes(_bytes(_tissue(1500, 1500), "PNG"))
    assert "downscaled" in codes(p) and "aspect" not in codes(p)


def test_uniform_and_low_colour_heuristics():
    p = prepare_bytes(_bytes(Image.new("RGB", (64, 64), (128, 128, 128)), "PNG"))
    assert {"uniform", "low_colour"} <= codes(p)
    assert codes(prepare_bytes(_bytes(_tissue(), "PNG"))) == set()


@pytest.mark.parametrize("data,msg", [(b"", "empty"), (b"not an image at all", "not a readable image")])
def test_unreadable_input(data, msg):
    with pytest.raises(InputError, match=msg):
        prepare_bytes(data)


def test_truncated_png_is_refused():
    raw = _bytes(_tissue(256, 256), "PNG")
    with pytest.raises(InputError):
        prepare_bytes(raw[: len(raw) // 2])


def test_too_large_file_is_refused_before_decoding():
    with pytest.raises(InputError, match="larger than 10 MB"):
        prepare_bytes(b"\x89PNG" + b"0" * MAX_BYTES)


def test_unsupported_format_is_refused():
    with pytest.raises(InputError, match="Unsupported format GIF"):
        prepare_bytes(_bytes(_tissue(), "GIF"))


def test_excessive_dimensions_are_refused():
    with pytest.raises(InputError, match="Unsupported dimensions"):
        prepare_bytes(_bytes(Image.new("L", (9000, 2)), "PNG"))


def test_prepare_array_rejects_other_layouts():
    assert prepare_array(np.zeros((64, 64, 3), np.uint8)).array.shape == (64, 64, 3)
    with pytest.raises(InputError):
        prepare_array(np.zeros((64, 64, 3), np.float32))
    with pytest.raises(InputError):
        prepare_array(np.zeros((32, 32, 3), np.uint8))
