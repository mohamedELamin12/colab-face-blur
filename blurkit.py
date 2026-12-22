"""Pure-NumPy face-obscuring helpers for privacy blurring.

The notebook detects faces with MTCNN (facenet-pytorch) and then calls these
helpers to blur, pixelate or black out every detected face, with a feathered
elliptical mask. Keeping this module free of torch/PIL means it can be
unit-tested anywhere.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "expand_box",
    "box_blur",
    "gaussian_blur",
    "pixelate",
    "feather_mask",
    "blur_faces",
]


def _to_float_rgb(image):
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.ndim != 3 or arr.shape[2] not in (1, 3):
        raise ValueError("image must have shape (H, W) or (H, W, 3)")
    return arr.astype(np.float64)


def _finish(out, original):
    out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    if np.asarray(original).ndim == 2:
        out = out[..., 0]
    return out


def _box_blur_1d(arr, radius, axis):
    if radius <= 0:
        return arr
    pad = [(0, 0)] * arr.ndim
    pad[axis] = (radius, radius)
    padded = np.pad(arr, pad, mode="edge")
    cumsum = np.cumsum(padded, axis=axis, dtype=np.float64)
    zero_shape = list(cumsum.shape)
    zero_shape[axis] = 1
    cumsum = np.concatenate([np.zeros(zero_shape, dtype=np.float64), cumsum], axis=axis)
    n = arr.shape[axis]
    window = 2 * radius + 1
    hi = np.take(cumsum, np.arange(window, window + n), axis=axis)
    lo = np.take(cumsum, np.arange(0, n), axis=axis)
    return (hi - lo) / window


def expand_box(box, margin=0.3, width=None, height=None):
    """Expand ``(x1, y1, x2, y2)`` by ``margin`` of its size on every side.

    When ``width``/``height`` are given the result is clamped to the image.
    """
    if len(box) != 4:
        raise ValueError("box must be (x1, y1, x2, y2)")
    x1, y1, x2, y2 = (float(v) for v in box)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    box_w, box_h = x2 - x1, y2 - y1
    x1 -= box_w * margin
    x2 += box_w * margin
    y1 -= box_h * margin
    y2 += box_h * margin
    if width is not None:
        x1 = max(0.0, x1)
        x2 = min(float(width), x2)
    if height is not None:
        y1 = max(0.0, y1)
        y2 = min(float(height), y2)
    return (x1, y1, x2, y2)


def box_blur(image, radius):
    """Blur with a ``(2r+1) x (2r+1)`` box filter, clamping at the borders."""
    arr = _to_float_rgb(image)
    radius = int(radius)
    if radius < 0:
        raise ValueError("radius must be >= 0")
    if radius == 0:
        return _finish(arr, image)
    out = _box_blur_1d(arr, radius, axis=0)
    out = _box_blur_1d(out, radius, axis=1)
    return _finish(out, image)


def gaussian_blur(image, radius, passes=3):
    """Approximate a Gaussian blur by running a box blur ``passes`` times.

    Three passes with box radius ``r / sqrt(3)`` approximate a Gaussian with
    standard deviation about ``r``.
    """
    arr = _to_float_rgb(image)
    radius = int(radius)
    passes = int(passes)
    if radius < 0 or passes < 1:
        raise ValueError("radius must be >= 0 and passes >= 1")
    if radius == 0:
        return _finish(arr, image)
    box_radius = max(1, int(round(radius / np.sqrt(passes))))
    out = arr
    for _ in range(passes):
        out = _box_blur_1d(out, box_radius, axis=0)
        out = _box_blur_1d(out, box_radius, axis=1)
    return _finish(out, image)


def pixelate(image, block=8):
    """Pixelate the whole image by averaging ``block`` x ``block`` cells."""
    arr = _to_float_rgb(image)
    block = int(block)
    if block < 1:
        raise ValueError("block must be >= 1")
    height, width = arr.shape[:2]
    out = arr.copy()
    for y in range(0, height, block):
        for x in range(0, width, block):
            cell = arr[y:y + block, x:x + block]
            out[y:y + block, x:x + block] = cell.mean(axis=(0, 1))
    return _finish(out, image)


def feather_mask(height, width, feather=0.2, shape="ellipse"):
    """Soft mask in ``[0, 1]`` covering an ellipse or rectangle.

    The mask is 1 in the centre and fades to 0 over the outer ``feather``
    fraction of the radius using smoothstep. ``feather=0`` gives a hard mask.
    """
    height, width = int(height), int(width)
    if height < 1 or width < 1:
        raise ValueError("height and width must be >= 1")
    if not 0.0 <= float(feather) < 1.0:
        raise ValueError("feather must be in [0, 1)")
    if shape not in ("ellipse", "rect"):
        raise ValueError("shape must be 'ellipse' or 'rect'")
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    rx, ry = max(width / 2.0, 1.0), max(height / 2.0, 1.0)
    u = (xx - cx) / rx
    v = (yy - cy) / ry
    if shape == "ellipse":
        distance = np.sqrt(u * u + v * v)
    else:
        distance = np.maximum(np.abs(u), np.abs(v))
    if feather == 0.0:
        return (distance <= 1.0).astype(np.float32)
    inner, outer = 1.0 - float(feather), 1.0
    t = np.clip((outer - distance) / (outer - inner), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def blur_faces(
    image,
    boxes,
    mode="blur",
    margin=0.3,
    strength=0.05,
    feather=0.2,
    min_blur=2,
    pixel_block=None,
    shape="ellipse",
):
    """Obscure every face box and return a new uint8 RGB image.

    Parameters
    ----------
    boxes : iterable of (x1, y1, x2, y2) pixel boxes.
    mode : ``"blur"`` (Gaussian-like), ``"pixelate"`` or ``"black"``.
    margin : expand each box by this fraction of its size before obscuring.
    strength : blur radius as a fraction of the shorter box side.
    feather : soft edge width as a fraction of the mask radius (0 = hard).
    pixel_block : pixelate block size; defaults to 1/10 of the shorter side.
    shape : mask shape, ``"ellipse"`` (natural for faces) or ``"rect"``.
    """
    if mode not in ("blur", "pixelate", "black"):
        raise ValueError("mode must be 'blur', 'pixelate' or 'black'")
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("image must have shape (H, W, 3)")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    out = arr.copy()
    height, width = arr.shape[:2]
    for box in boxes or []:
        x1, y1, x2, y2 = expand_box(box, margin=margin, width=width, height=height)
        ix1, iy1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
        ix2, iy2 = min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))
        if ix2 - ix1 < 1 or iy2 - iy1 < 1:
            continue
        # Preserve earlier obscuring where face boxes overlap.
        region = out[iy1:iy2, ix1:ix2]
        short_side = min(region.shape[0], region.shape[1])
        if mode == "blur":
            radius = max(int(min_blur), int(round(short_side * float(strength))))
            obscured = gaussian_blur(region, radius)
        elif mode == "pixelate":
            block = pixel_block or max(2, int(round(short_side / 10.0)))
            obscured = pixelate(region, block=block)
        else:
            obscured = np.zeros_like(region)
        mask = feather_mask(region.shape[0], region.shape[1], feather=feather, shape=shape)[..., None]
        blended = region.astype(np.float32) * (1.0 - mask) + obscured.astype(np.float32) * mask
        out[iy1:iy2, ix1:ix2] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return out
