"""Sliding-window inference over a whole scene, for models that take fixed-size tiles.

The reference results were produced with this tiling: windows of ``tile`` pixels, stepped by
``tile - 2 * margin``, the first one starting ``margin`` pixels before the image; outside
the image a window reads zeros (which is also what nodata is). Each window's output loses
``margin`` pixels on every side, so every pixel of the result comes from the centre of
exactly one window. Use the same settings to reproduce a published number; anything else
is a different (and possibly better) inference, and should be reported as such.
"""
import math
from typing import Callable

import numpy as np

TILE, MARGIN = 1024, 32


def predict_tiled(image: np.ndarray, fn: Callable[[np.ndarray], np.ndarray], tile: int = TILE,
                  margin: int = MARGIN, batch_size: int = 1) -> np.ndarray:
    """Run *fn* over *image* ``(C, H, W)`` window by window; return ``(K, H, W)``.

    *fn* takes a batch ``(B, C, tile, tile)`` of the image's dtype and returns
    ``(B, K, tile, tile)`` — logits, probabilities, anything per pixel.
    """
    if image.ndim != 3:
        raise ValueError(f'expected (C, H, W), got {image.shape}')
    stride = tile - 2 * margin
    if stride <= 0:
        raise ValueError(f'margin {margin} leaves no stride in a {tile} px tile')
    c, h, w = image.shape
    ny, nx = math.ceil(h / stride), math.ceil(w / stride)
    padded = np.zeros((c, ny * stride + 2 * margin, nx * stride + 2 * margin), image.dtype)
    padded[:, margin:margin + h, margin:margin + w] = image
    origins = [(i * stride, j * stride) for i in range(ny) for j in range(nx)]

    out = None
    for k in range(0, len(origins), batch_size):
        chunk = origins[k:k + batch_size]
        batch = np.stack([padded[:, y:y + tile, x:x + tile] for y, x in chunk])
        res = np.asarray(fn(batch))
        if res.ndim != 4 or res.shape[0] != len(chunk) or res.shape[2:] != (tile, tile):
            raise ValueError(f'fn returned {res.shape}; expected ({len(chunk)}, K, {tile}, {tile})')
        if out is None:
            out = np.zeros((res.shape[1], ny * stride, nx * stride), res.dtype)
        for (y, x), r in zip(chunk, res):
            out[:, y:y + stride, x:x + stride] = r[:, margin:tile - margin, margin:tile - margin]
    return out[:, :h, :w]
