"""VR180 stereo (side by side) -> a flat (pinhole) view of one eye, plus depth from the stereo pair.

Projection
----------
Each eye of a VR180 picture covers 180 x 180 degrees, either as a half equirectangular image (what
almost every VR180 video file uses) or as an equidistant fisheye circle (raw dual fisheye camera
output). For every pixel of the flat output we take its viewing direction, rotate it by the
chosen pitch and yaw, and read the eye image where that direction is (bilinear).

Rectification and depth
-----------------------
Both eyes of a VR180 camera look the same way and sit side by side, IPD apart. Projected onto the
same flat image plane (same orientation, same focal length) they form a rectified stereo pair: a
point shows up on the same row in both, shifted horizontally by disparity = f * IPD / Z.
Pitch keeps this property, yaw does not (the eyes would no longer sit side by side in the
picture). So the matching is done in a view with the output's pitch but no yaw, whose window
covers every ray of the output; the result is then sampled along the output's rays.

Matching is semi-global matching (SGM, Hirschmueller 2008) on a census transform, with 4 paths,
sub-pixel refinement, a left/right consistency check and occlusions filled from the background.
All in torch, so it runs on the GPU ComfyUI uses and needs nothing extra installed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

PROJECTIONS = ["half equirectangular (VR180)", "fisheye (equidistant)"]
LAYOUTS = ["side by side (left | right)", "side by side (right | left)", "over-under (left on top)",
           "over-under (right on top)"]
EYES = ["left", "right"]


@dataclass
class FlatSettings:
    eye: str = "left"
    projection: str = PROJECTIONS[0]
    layout: str = LAYOUTS[0]
    fisheye_fov_deg: float = 180.0  # only for fisheye: the angle the circle covers
    hfov_deg: float = 90.0          # of the flat output
    yaw_deg: float = 0.0            # + = look right
    pitch_deg: float = 0.0          # + = look up
    width: int = 1920
    height: int = 1080
    ipd_mm: float = 64.0            # the distance between the camera's lenses
    depth_width: int = 960          # width of the matching window in pixels
    max_disparity_px: int = 0       # 0 = from min_depth_m
    min_depth_m: float = 0.5
    max_depth_m: float = 1000.0     # what "infinitely far" is written as in metric depth
    smoothness: float = 1.0         # multiplies the SGM penalties
    consistency_px: float = 1.0     # left/right check tolerance (0 = off)
    depth_blur_px: float = 0.0      # in output pixels, on inverse depth

    def focal(self) -> float:
        return (self.width / 2) / math.tan(math.radians(min(max(self.hfov_deg, 1.0), 179.0)) / 2)


# ---- splitting the SBS picture ---------------------------------------------------------------

def split_eyes(frames: torch.Tensor, layout: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, H, W, C) stereo picture -> (left, right) eye images."""
    _, H, W, _ = frames.shape
    if layout.startswith("side by side"):
        a, b = frames[:, :, : W // 2], frames[:, :, W // 2: W // 2 * 2]
    elif layout.startswith("over-under"):
        a, b = frames[:, : H // 2], frames[:, H // 2: H // 2 * 2]
    else:
        raise ValueError(f"Unknown layout '{layout}'. Use one of: {', '.join(LAYOUTS)}")
    return (b, a) if "(right" in layout else (a, b)


# ---- geometry --------------------------------------------------------------------------------

def rotation(yaw_deg: float, pitch_deg: float, device=None) -> torch.Tensor:
    """Camera -> world rotation (x right, y down, z forward). Pitch first, then yaw."""
    p, y = math.radians(pitch_deg), math.radians(yaw_deg)
    pitch = torch.tensor([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]],
                         dtype=torch.float32, device=device)
    yaw = torch.tensor([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]],
                       dtype=torch.float32, device=device)
    # pitch up = forward turns towards -y (y points down)
    return yaw @ pitch


def pinhole_rays(width: int, height: int, focal: float, cx: float, cy: float, device=None) -> torch.Tensor:
    """(H, W, 3) un-normalised camera rays (x, y, 1) through pixel centres."""
    xs = (torch.arange(width, device=device, dtype=torch.float32) + 0.5 - cx) / focal
    ys = (torch.arange(height, device=device, dtype=torch.float32) + 0.5 - cy) / focal
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([x, y, torch.ones_like(x)], dim=-1)


def eye_grid(dirs: torch.Tensor, settings: FlatSettings) -> torch.Tensor:
    """World directions (..., 3) -> grid_sample coordinates (..., 2) in one eye's image.
    Directions the eye image doesn't cover get coordinates outside -1..1."""
    d = dirs / dirs.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    x, y, z = d.unbind(-1)
    if settings.projection.startswith("fisheye"):
        theta = torch.acos(z.clamp(-1, 1))
        r = theta / math.radians(settings.fisheye_fov_deg / 2)  # 1 at the circle's edge
        rho = torch.sqrt(x * x + y * y).clamp(min=1e-12)
        gx, gy = r * x / rho, r * y / rho
        outside = r > 1
    else:  # half equirectangular: columns = longitude, rows = latitude, both -90..90 degrees
        lon = torch.atan2(x, z)
        lat = torch.asin(y.clamp(-1, 1))
        gx, gy = lon / (math.pi / 2), lat / (math.pi / 2)
        outside = z < 0
    grid = torch.stack([gx, gy], dim=-1)
    return torch.where(outside[..., None], torch.full_like(grid, -3.0), grid)


def sample(img: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """img (B, C, H, W), grid (H', W', 2) -> (B, C, H', W'), black outside."""
    g = grid[None].expand(img.shape[0], *grid.shape)
    return F.grid_sample(img, g, mode="bilinear", padding_mode="zeros", align_corners=False)


def flat_view(eye_img: torch.Tensor, settings: FlatSettings) -> torch.Tensor:
    """One eye (B, H, W, 3) -> the flat view (B, height, width, 3)."""
    dev = eye_img.device
    rays = pinhole_rays(settings.width, settings.height, settings.focal(), settings.width / 2, settings.height / 2, dev)
    dirs = rays @ rotation(settings.yaw_deg, settings.pitch_deg, dev).T
    return flat_view_dirs(eye_img, dirs, settings, settings.focal() * math.pi / 180)


def eye_px_per_degree(eye_img: torch.Tensor, settings: FlatSettings) -> float:
    fov = settings.fisheye_fov_deg if settings.projection.startswith("fisheye") else 180.0
    return eye_img.shape[2] / fov


def flat_view_dirs(eye_img: torch.Tensor, dirs: torch.Tensor, settings: FlatSettings,
                   px_per_degree: float | None = None) -> torch.Tensor:
    """Sample one eye (B, H, W, 3) along world directions (h, w, 3) -> (B, h, w, 3).
    px_per_degree: the output's sharpness at its centre. If the eye is much sharper it is first
    shrunk smoothly, so fine detail doesn't turn into jagged noise (aliasing)."""
    img = eye_img.permute(0, 3, 1, 2)
    if px_per_degree:
        factor = px_per_degree / eye_px_per_degree(eye_img, settings)
        if factor < 0.8:
            size = (max(int(round(img.shape[2] * factor)), 8), max(int(round(img.shape[3] * factor)), 8))
            img = F.interpolate(img, size=size, mode="bilinear", antialias=True, align_corners=False)
    out = sample(img, eye_grid(dirs, settings))
    return out.permute(0, 2, 3, 1).clamp(0, 1)


# ---- stereo matching -------------------------------------------------------------------------

def census(gray: torch.Tensor, radius: int = 3) -> torch.Tensor:
    """(B, H, W) -> (B, K, H, W) bool: is each neighbour in a (2r+1)^2 window brighter than the centre."""
    p = F.pad(gray[:, None], (radius,) * 4, mode="replicate")[:, 0]
    H, W = gray.shape[-2:]
    bits = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            bits.append(p[:, radius + dy: radius + dy + H, radius + dx: radius + dx + W] > gray)
    return torch.stack(bits, dim=1)


def cost_volume(left: torch.Tensor, right: torch.Tensor, d_min: int, d_max: int) -> torch.Tensor:
    """Census Hamming distance (B, D, H, W) for disparities d_min..d_max: left pixel x vs right x - d.
    Where x - d leaves the right image the cost is the average, so it decides nothing."""
    cl, cr = census(left), census(right)
    B, K, H, W = cl.shape
    vol = torch.empty((B, d_max - d_min + 1, H, W), device=left.device, dtype=torch.float32)
    for i, d in enumerate(range(d_min, d_max + 1)):
        shifted = torch.full_like(cr, False)
        if d >= 0:
            shifted[..., d:] = cr[..., : W - d] if d else cr
        else:
            shifted[..., : W + d] = cr[..., -d:]
        c = (cl ^ shifted).sum(1, dtype=torch.float32)
        if d > 0:
            c[..., :d] = K / 2
        elif d < 0:
            c[..., W + d:] = K / 2
        vol[:, i] = c
    # a 3x3 box sum makes the cost far less noisy, at little cost to edges
    return F.avg_pool2d(vol.view(B * vol.shape[1], 1, H, W), 3, stride=1, padding=1,
                        count_include_pad=False).view_as(vol) * 9


def _aggregate_path(cost: torch.Tensor, dim: int, reverse: bool, p1: float, p2: torch.Tensor) -> torch.Tensor:
    """One SGM path along dim (2 = rows top->bottom, 3 = columns left->right). cost (B, D, H, W).
    p2 (B, 1, H, W): the big-jump penalty, lower where the image has an edge."""
    n = cost.shape[dim]
    out = torch.empty_like(cost)
    order = range(n - 1, -1, -1) if reverse else range(n)
    prev = None
    for i in order:
        c = cost.select(dim, i)
        if prev is None:
            cur = c
        else:
            pmin = prev.min(1, keepdim=True).values
            up = F.pad(prev[:, 1:], (0, 0, 0, 1), value=float("inf"))
            down = F.pad(prev[:, :-1], (0, 0, 1, 0), value=float("inf"))
            best = torch.minimum(torch.minimum(prev, pmin + p2.select(dim, i)), torch.minimum(up, down) + p1)
            cur = c + best - pmin
        out.select(dim, i).copy_(cur)
        prev = cur
    return out


def sgm(cost: torch.Tensor, gray: torch.Tensor, smoothness: float = 1.0) -> torch.Tensor:
    """Sum of 4 aggregation paths (B, D, H, W)."""
    K = 48.0  # census bits for radius 3; costs are box sums of 9 of those
    p1 = 0.25 * K * smoothness
    # P2 adapts to the image: jumps in depth are cheaper across visible edges
    grad = torch.zeros_like(gray)
    grad[..., 1:] = (gray[..., 1:] - gray[..., :-1]).abs()
    grad[..., 1:, :] = torch.maximum(grad[..., 1:, :], (gray[..., 1:, :] - gray[..., :-1, :]).abs())
    p2 = (2.0 * K * smoothness / (1 + grad * 20))[:, None].clamp(min=p1 * 1.5)
    total = _aggregate_path(cost, 3, False, p1, p2)
    total += _aggregate_path(cost, 3, True, p1, p2)
    total += _aggregate_path(cost, 2, False, p1, p2)
    total += _aggregate_path(cost, 2, True, p1, p2)
    return total


def _subpixel(vol: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Parabola through the cost at idx - 1, idx, idx + 1."""
    D = vol.shape[1]
    i0 = idx.clamp(1, D - 2)
    c0 = vol.gather(1, (i0 - 1)[:, None])[:, 0]
    c1 = vol.gather(1, i0[:, None])[:, 0]
    c2 = vol.gather(1, (i0 + 1)[:, None])[:, 0]
    denom = c0 - 2 * c1 + c2
    off = torch.where(denom > 1e-6, 0.5 * (c0 - c2) / denom.clamp(min=1e-6), torch.zeros_like(denom))
    edge = (idx == 0) | (idx == D - 1)
    return idx.float() + torch.where(edge, torch.zeros_like(off), (i0 - idx).float() + off.clamp(-0.5, 0.5))


def fill_from_background(disp: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Replace invalid pixels with the smaller (farther) of the nearest valid values to their left
    and right on the same row. Occlusions are background, so that's usually right."""
    B, H, W = disp.shape
    cols = torch.arange(W, device=disp.device).expand(B, H, W)
    left_idx = torch.where(valid, cols, torch.full_like(cols, -1)).cummax(-1).values
    right_idx = torch.where(valid, cols, torch.full_like(cols, W)).flip(-1).cummin(-1).values.flip(-1)
    big = torch.full_like(disp, float("inf"))
    from_left = torch.where(left_idx >= 0, disp.gather(-1, left_idx.clamp(min=0)), big)
    from_right = torch.where(right_idx < W, disp.gather(-1, right_idx.clamp(max=W - 1)), big)
    filled = torch.minimum(from_left, from_right)
    filled = torch.where(torch.isinf(filled), torch.zeros_like(filled), filled)
    return torch.where(valid, disp, filled)


def median3(x: torch.Tensor) -> torch.Tensor:
    """3x3 median of (B, H, W)."""
    p = F.pad(x[:, None], (1, 1, 1, 1), mode="replicate")
    return p.unfold(2, 3, 1).unfold(3, 3, 1).reshape(*x.shape, 9).median(-1).values


def match(left: torch.Tensor, right: torch.Tensor, d_min: int, d_max: int, smoothness: float = 1.0,
          consistency_px: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Disparity of the left image (B, H, W) in pixels (left x - right x), and where it passed the
    left/right check. left, right: (B, H, W) grey 0..1 of a rectified pair."""
    vol = sgm(cost_volume(left, right, d_min, d_max), left, smoothness)
    idx = vol.argmin(1)
    disp = _subpixel(vol, idx) + d_min
    valid = torch.ones_like(disp, dtype=torch.bool)
    if consistency_px > 0:
        # the right image's disparity from the same volume: S_R(x, d) = S_L(x + d, d)
        B, D, H, W = vol.shape
        cols = torch.arange(W, device=vol.device)
        ds = torch.arange(d_min, d_max + 1, device=vol.device)
        src = (cols[None, :] + ds[:, None])                       # (D, W)
        inside = (src >= 0) & (src < W)
        vol_r = vol.gather(3, src.clamp(0, W - 1)[None, :, None, :].expand(B, D, H, W))
        vol_r = torch.where(inside[None, :, None, :], vol_r, torch.full_like(vol_r, float("inf")))
        disp_r = vol_r.argmin(1).float() + d_min                  # (B, H, W), indexed by right x
        xr = (cols[None, None, :] - disp.round()).long()
        ok = (xr >= 0) & (xr < W)
        back = disp_r.gather(-1, xr.clamp(0, W - 1))
        valid = ok & ((back - disp).abs() <= consistency_px)
        del vol_r
    del vol
    disp = fill_from_background(disp, valid)
    return median3(disp), valid


def _grey(img: torch.Tensor) -> torch.Tensor:
    return (img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114)


def stereo_depth(left_eye: torch.Tensor, right_eye: torch.Tensor, settings: FlatSettings,
                 reference: str = "left") -> tuple[torch.Tensor, dict]:
    """Inverse z-depth (1/metres, 0 = infinitely far) of the flat output view, seen from the
    reference eye: (B, height, width). Also returns some numbers for the info text."""
    dev = left_eye.device
    s = settings
    r_out = rotation(s.yaw_deg, s.pitch_deg, dev)
    r_rect = rotation(0.0, s.pitch_deg, dev)
    to_rect = r_rect.T @ r_out                                        # output camera -> matching camera
    out_rays = pinhole_rays(s.width, s.height, s.focal(), s.width / 2, s.height / 2, dev) @ to_rect.T
    z = out_rays[..., 2].clamp(min=math.cos(math.radians(80)) * out_rays.norm(dim=-1))
    xn, yn = out_rays[..., 0] / z, out_rays[..., 1] / z               # where output rays hit the matching plane
    x0, x1, y0, y1 = float(xn.min()), float(xn.max()), float(yn.min()), float(yn.max())
    mw = max(int(s.depth_width), 32)
    f = mw / max(x1 - x0, 1e-6)
    mh = max(int(round((y1 - y0) * f)), 16)
    pad = 8  # matching is unreliable at the window's edges, so look a little further
    mw_p, mh_p = mw + 2 * pad, mh + 2 * pad
    cx, cy = -x0 * f + pad, -y0 * f + pad
    rays = pinhole_rays(mw_p, mh_p, f, cx, cy, dev) @ r_rect.T

    views = [_grey(flat_view_dirs(e, rays, s, f * math.pi / 180)) for e in (left_eye, right_eye)]
    a, b = views
    if reference == "right":  # mirror both so the right eye becomes the "left" of the pair
        a, b = b.flip(-1), a.flip(-1)
    ipd = s.ipd_mm / 1000
    d_max = s.max_disparity_px or int(math.ceil(f * ipd / max(s.min_depth_m, 0.05)))
    d_max = max(d_max, 4)
    d_min = -max(2, d_max // 32)  # a little room for slightly misaligned rigs
    disp, valid = match(a, b, d_min, d_max, s.smoothness, s.consistency_px)
    if reference == "right":
        disp, valid = disp.flip(-1), valid.flip(-1)
    inv_rect = disp.clamp(min=0) / (f * ipd)                          # 1 / Z in the matching camera

    # sample at the output's rays and turn matching-camera Z into output-camera Z
    gx = ((xn * f + cx) / mw_p) * 2 - 1
    gy = ((yn * f + cy) / mh_p) * 2 - 1
    grid = torch.stack([gx, gy], dim=-1)
    inv = sample(inv_rect[:, None], grid)[:, 0]                       # (B, height, width)
    inv = inv * out_rays[..., 2].clamp(min=1e-6)                      # Z_out = Z_rect / ray_z
    if s.depth_blur_px > 0:
        from .vr180 import gaussian_blur
        inv = gaussian_blur(inv[:, None], s.depth_blur_px)[:, 0]
    inv = inv.clamp(0, 1 / max(s.min_depth_m, 1e-3))
    stats = {"matching_size": (mw, mh), "disparity_range": (d_min, d_max),
             "matched_percent": float(valid.float().mean()) * 100}
    return inv, stats


# ---- the whole conversion --------------------------------------------------------------------

@dataclass
class FlatResult:
    image: torch.Tensor        # (B, h, w, 3) the chosen eye
    other_eye: torch.Tensor    # (B, h, w, 3) the other eye, same view
    inv_depth: torch.Tensor | None  # (B, h, w) 1/metres, or None without depth
    stats: dict


def convert(frames: torch.Tensor, settings: FlatSettings, with_depth: bool = True) -> FlatResult:
    """frames: (B, H, W, 3+) stereo pictures 0..1 on the device to work on."""
    left, right = split_eyes(frames[..., :3].float(), settings.layout)
    main, other = (left, right) if settings.eye == "left" else (right, left)
    image, other_img = flat_view(main, settings), flat_view(other, settings)
    inv, stats = (stereo_depth(left, right, settings, settings.eye) if with_depth else (None, {}))
    return FlatResult(image, other_img, inv, stats)


def inv_to_metric(inv: torch.Tensor, max_depth_m: float) -> torch.Tensor:
    """1/metres -> metres, with 'infinitely far' written as max_depth_m."""
    return (1.0 / inv.clamp(min=1.0 / max(max_depth_m, 1e-3))).clamp(max=max_depth_m)


def inv_to_preview(inv: torch.Tensor, near_m: float, far_m: float) -> torch.Tensor:
    """1/metres -> 0..1, near = white, linear in 1/distance between far_m (black) and near_m (white).
    The same mapping as 'disparity map, near = white' in Depth to VR180 Stereo, so it round-trips."""
    lo, hi = 1 / max(far_m, 1e-3), 1 / max(near_m, 1e-3)
    return ((inv - lo) / max(hi - lo, 1e-9)).clamp(0, 1)
