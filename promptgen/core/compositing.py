"""Colour keying (a solid background colour -> soft alpha) and pasting one picture over another.

Images are (B, H, W, C) float tensors in 0..1, alpha is (B, H, W) with 1 = keep (opaque), like ComfyUI's own
compositing (ImageCompositeMasked). Note that Load Image's MASK is the other way round (1 = transparent).
"""

from __future__ import annotations

import re


def parse_color(text: str) -> tuple[float, float, float]:
    """'#ffffff', 'fff', '255,255,255' or '1.0, 1.0, 1.0' -> (r, g, b) in 0..1."""
    s = text.strip().lower()
    m = re.fullmatch(r"#?([0-9a-f]{6}|[0-9a-f]{3})", s)
    if m:
        h = m.group(1)
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    parts = [p for p in re.split(r"[\s,;]+", s) if p]
    if len(parts) == 3:
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            vals = None
        if vals is not None:
            if all(v <= 1.0 for v in vals) and any("." in p for p in parts):
                return tuple(min(max(v, 0.0), 1.0) for v in vals)
            return tuple(min(max(v, 0.0), 255.0) / 255.0 for v in vals)
    raise ValueError(f"Can't read the colour {text!r}. Use e.g. #ffffff or 255,255,255.")


def unmix_alpha(images, color):
    """The least opacity a pixel needs to be "some colour over the key colour" (like GIMP's Color to Alpha).

    A red edge pixel that is half red, half white gives 0.5; pure red gives 1; the key colour gives 0. Colours
    close to the key (e.g. light grey on white) give small values too, which ``key_alpha`` fixes with
    ``softness``.
    """
    import torch

    key = torch.tensor(color, dtype=images.dtype, device=images.device)
    diff = images[..., :3] - key
    room = torch.where(diff > 0, 1 - key, key).clamp_min(1e-6)  # how far the channel could go from the key
    return (diff.abs() / room).amax(-1).clamp(0, 1)


def key_alpha(images, color, tolerance: float, softness: float):
    """Alpha (B, H, W): 0 where a pixel is within ``tolerance`` of ``color``, rising evenly to 1 over the next
    ``softness``. Distances are how much of the pixel is not the key colour (``unmix_alpha``, 0..1), so the
    half-covered pixels along an edge get in-between alpha: antialiased edges."""
    dist = unmix_alpha(images, color)
    if softness <= 0:
        return (dist > tolerance).to(images.dtype)
    return ((dist - tolerance) / softness).clamp(0, 1)


def shrink_alpha(alpha, pixels: int):
    """Erode the alpha by ``pixels`` (roughly round: alternating square and cross steps). Removes fringes."""
    import torch.nn.functional as F

    if pixels <= 0:
        return alpha
    a = alpha[:, None]
    for i in range(pixels):
        if i % 2 == 0:
            a = -F.max_pool2d(-a, 3, stride=1, padding=1)
        else:  # cross: min of a horizontal and a vertical 3-tap step
            h = -F.max_pool2d(-a, (1, 3), stride=1, padding=(0, 1))
            v = -F.max_pool2d(-a, (3, 1), stride=1, padding=(1, 0))
            a = h.minimum(v)
    return a[:, 0]


def blur_alpha(alpha, radius: float):
    """Gaussian blur with sigma = ``radius`` / 2, to soften a shrunk edge again."""
    import torch
    import torch.nn.functional as F

    if radius <= 0:
        return alpha
    sigma = radius / 2
    r = max(1, int(round(radius * 1.5)))
    x = torch.arange(-r, r + 1, dtype=alpha.dtype, device=alpha.device)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    a = alpha[:, None]
    a = F.conv2d(F.pad(a, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    a = F.conv2d(F.pad(a, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return a[:, 0]


def remove_spill(images, alpha, color):
    """Take the key colour back out of half-transparent edge pixels (they are a mix of the subject and the
    background): subject = (pixel - (1 - alpha) * key) / alpha. Fully transparent pixels are left alone."""
    import torch

    key = torch.tensor(color, dtype=images.dtype, device=images.device)
    a = alpha[..., None]
    rgb = images[..., :3]
    fixed = (rgb - (1 - a) * key) / a.clamp_min(1e-3)
    out = torch.where(a > 1e-3, fixed.clamp(0, 1), rgb)
    return torch.cat([out, images[..., 3:]], -1) if images.shape[-1] > 3 else out


def color_key(images, color, tolerance=0.1, softness=0.1, shrink_px=1, feather_px=0.0, despill=True):
    """(image, alpha): ``images`` with the key colour taken out of the edges, and its alpha (1 = keep)."""
    raw = key_alpha(images, color, tolerance, softness)
    out = remove_spill(images, raw, color) if despill else images
    alpha = blur_alpha(shrink_alpha(raw, shrink_px), feather_px)
    return out, alpha


def _match_batch(x, n):
    return x if x.shape[0] == n else x[:1].expand(n, *x.shape[1:]) if x.shape[0] == 1 else x[:n]


def _resize(x, h, w):
    """(B, H, W, C) -> (B, h, w, C), smooth both up and down."""
    import torch.nn.functional as F

    if x.shape[1:3] == (h, w):
        return x
    y = F.interpolate(x.permute(0, 3, 1, 2), size=(h, w), mode="bilinear", align_corners=False,
                      antialias=h < x.shape[1] or w < x.shape[2])
    return y.permute(0, 2, 3, 1)


def composite(background, foreground, alpha=None, x_offset=0, y_offset=0, scale=1.0, opacity=1.0,
              return_mask=False):
    """Paste ``foreground`` (scaled by ``scale``) over ``background``. With offsets 0 its centre is on the
    background's centre; x_offset moves it right, y_offset down, in background pixels. Parts outside the
    background are cut off. ``alpha`` (B, H, W, 1 = foreground) may be any size; it is stretched to the
    foreground. Batches: either side may be a single picture, which is used for every frame.

    With ``return_mask`` it returns (image, mask): mask (B, H, W) is the foreground's alpha (with opacity) as
    placed on the background, 0 everywhere else."""
    import torch

    if scale <= 0:
        raise ValueError("scale must be more than 0.")
    n = max(background.shape[0], foreground.shape[0], alpha.shape[0] if alpha is not None else 1)
    bg = _match_batch(background, n)[..., :3].float()
    fg = _match_batch(foreground, n)[..., :3].float()
    if alpha is None:
        a = torch.ones(fg.shape[:3], device=fg.device)
    else:
        a = _match_batch(alpha.to(fg.device).float(), n)
    if a.shape[1:] != fg.shape[1:3]:
        a = _resize(a[..., None], fg.shape[1], fg.shape[2])[..., 0]
    bh, bw = bg.shape[1:3]
    fh, fw = max(1, round(fg.shape[1] * scale)), max(1, round(fg.shape[2] * scale))
    fg, a = _resize(fg, fh, fw), _resize(a[..., None], fh, fw)[..., 0].clamp(0, 1) * opacity

    top, left = (bh - fh) // 2 + y_offset, (bw - fw) // 2 + x_offset
    y0, y1, x0, x1 = max(top, 0), min(top + fh, bh), max(left, 0), min(left + fw, bw)
    out = bg.clone()
    mask = torch.zeros(bg.shape[:3], device=bg.device)
    if y0 < y1 and x0 < x1:  # else entirely outside
        f = fg[:, y0 - top:y1 - top, x0 - left:x1 - left]
        m = a[:, y0 - top:y1 - top, x0 - left:x1 - left]
        out[:, y0:y1, x0:x1] = bg[:, y0:y1, x0:x1] * (1 - m[..., None]) + f * m[..., None]
        mask[:, y0:y1, x0:x1] = m
    return (out, mask) if return_mask else out
