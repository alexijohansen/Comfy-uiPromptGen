"""Fake perspective: squeeze or stretch a picture into a trapezium (wider or narrower at the top than the bottom).

Works backwards like the VR180 code: for every output pixel we work out where it comes from in the input and
sample there with ``grid_sample``. Coordinates are ComfyUI-free normalised ones (-1..1, pixel centres,
``align_corners=False``). Places that come from outside the picture get the nearest edge pixel
(``padding_mode="border"``), so a narrow side is filled with the colours of the picture's own edges.
"""

from __future__ import annotations

import numpy as np

INTERPOLATIONS = ("bilinear", "bicubic", "nearest")


def trapezium_homography(top: float, bottom: float, edge: float = 1.0) -> np.ndarray:
    """3x3 matrix taking output coordinates to input coordinates.

    The output trapezium has its top row (at y = -edge) ``top`` wide and its bottom row (at y = +edge)
    ``bottom`` wide (1.0 = the whole width), both centred; those rows come from the same rows of the input.
    Rows in between follow a real tilted plane, so they bunch up towards the narrow edge.
    """
    dst = [(-top, -edge), (top, -edge), (bottom, edge), (-bottom, edge)]  # output corners
    src = [(-1.0, -edge), (1.0, -edge), (1.0, edge), (-1.0, edge)]  # where they come from
    a, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b += [u, v]
    h = np.linalg.solve(np.array(a, dtype=np.float64), np.array(b, dtype=np.float64))
    return np.append(h, 1.0).reshape(3, 3)


def trapezium_grid(height: int, width: int, top: float, bottom: float, true_perspective: bool = False,
                   device=None):
    """Sampling grid (1, H, W, 2) for ``grid_sample``: x, y in -1..1 of the input for every output pixel."""
    import torch

    ys = (torch.arange(height, dtype=torch.float64, device=device) * 2 + 1) / height - 1
    xs = (torch.arange(width, dtype=torch.float64, device=device) * 2 + 1) / width - 1
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    # the first and last rows' centres: those rows get exactly the top and bottom width
    edge = 1 - 1 / height if height > 1 else 1.0
    if true_perspective and height > 1:
        m = torch.from_numpy(trapezium_homography(top, bottom, edge)).to(device)
        w = m[2, 0] * x + m[2, 1] * y + m[2, 2]
        sx = (m[0, 0] * x + m[0, 1] * y + m[0, 2]) / w
        sy = (m[1, 0] * x + m[1, 1] * y + m[1, 2]) / w
    else:
        # every row keeps its height and is scaled around the centre; the scale goes linearly top -> bottom
        scale = top + (bottom - top) * ((y + edge) / (2 * edge)).clamp(0, 1)
        sx, sy = x / scale, y
    return torch.stack([sx, sy], -1).float()[None]


def warp_trapezium(images, top_percent: float, bottom_percent: float, true_perspective: bool = False,
                   interpolation: str = "bilinear"):
    """Warp (B, H, W, C) float images so the top edge is ``top_percent`` and the bottom ``bottom_percent`` of
    the width. Same size out. Over 100% crops the sides of that part, under 100% fills them with edge pixels."""
    import torch

    if top_percent <= 0 or bottom_percent <= 0:
        raise ValueError("top and bottom width must be more than 0%.")
    if interpolation not in INTERPOLATIONS:
        raise ValueError(f"interpolation must be one of {', '.join(INTERPOLATIONS)}.")
    b, h, w, _ = images.shape
    top, bottom = top_percent / 100.0, bottom_percent / 100.0
    if top == 1.0 and bottom == 1.0:
        return images.clone()
    grid = trapezium_grid(h, w, top, bottom, true_perspective, images.device).expand(b, h, w, 2)
    out = torch.nn.functional.grid_sample(images.float().permute(0, 3, 1, 2), grid, mode=interpolation,
                                          padding_mode="border", align_corners=False)
    out = out.permute(0, 2, 3, 1)
    return out.clamp(0, 1) if interpolation == "bicubic" else out
