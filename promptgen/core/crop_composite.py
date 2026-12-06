"""Crop part of a big picture for a video model, then paste the generated frames back into the picture.

The crop keeps the picture's own pixels. The video model may make its frames at another size; they are
scaled back to the crop's size and blended in with a soft edge, and optionally their colour is matched to
the picture around the edge, where drift would show.

Images are ComfyUI IMAGE tensors: (B, H, W, C) float 0..1 on the CPU.
"""

from __future__ import annotations

from dataclasses import dataclass

COLOR_MODES = ("per frame (smoothed)", "first frame only", "off")


@dataclass
class CropBox:
    x: int
    y: int
    width: int
    height: int
    image_width: int
    image_height: int

    def touches(self) -> dict:
        """Which sides of the crop lie on the picture's border (nothing to blend into there)."""
        return {"left": self.x == 0, "top": self.y == 0,
                "right": self.x + self.width >= self.image_width,
                "bottom": self.y + self.height >= self.image_height}

    def describe(self) -> str:
        return (f"Crop {self.width}x{self.height} at ({self.x}, {self.y}) of a {self.image_width}x"
                f"{self.image_height} picture.")


def clamp_box(image_width: int, image_height: int, x: int, y: int, width: int, height: int) -> CropBox:
    """The box kept inside the picture; width / height 0 = to the right / bottom edge."""
    if image_width < 2 or image_height < 2:
        raise ValueError("The picture is too small to crop.")
    x, y = min(max(x, 0), image_width - 1), min(max(y, 0), image_height - 1)
    width = max(1, min(width if width > 0 else image_width, image_width - x))
    height = max(1, min(height if height > 0 else image_height, image_height - y))
    return CropBox(x, y, width, height, image_width, image_height)


def box_from_mask(mask) -> tuple[int, int, int, int] | None:
    """(x, y, width, height) around the painted part of a MASK ((H, W) or (B, H, W)), or None if empty."""
    import torch

    m = mask if mask.ndim == 2 else mask.amax(dim=0)
    ys, xs = torch.nonzero(m > 0.5, as_tuple=True)
    if not len(xs):
        return None
    x0, y0 = int(xs.min()), int(ys.min())
    return x0, y0, int(xs.max()) + 1 - x0, int(ys.max()) + 1 - y0


def resize(images, width: int, height: int):
    """Scale (B, H, W, C) images; bicubic with antialiasing so shrinking doesn't alias."""
    import torch.nn.functional as F

    if images.shape[1] == height and images.shape[2] == width:
        return images
    chw = images.movedim(-1, 1).float()
    out = F.interpolate(chw, size=(height, width), mode="bicubic", align_corners=False, antialias=True)
    return out.movedim(1, -1).clamp_(0.0, 1.0)


def crop_image(image, box: CropBox):
    """The crop of the first picture of `image`: (1, height, width, 3), a copy."""
    return image[:1, box.y:box.y + box.height, box.x:box.x + box.width, :3].clone()


def feather_mask(box: CropBox, feather: int):
    """(H, W) weight for the generated frames: 1 inside, falling smoothly to 0 at the crop's edges.

    Sides that lie on the picture's border are not faded: there is nothing to blend into there.
    """
    import torch

    h, w = box.height, box.width
    feather = max(0, min(feather, h // 2, w // 2))
    if feather == 0:
        return torch.ones((h, w))
    touches = box.touches()

    def ramp(n, fade_start, fade_end):
        d = torch.arange(n, dtype=torch.float32) + 0.5
        weight = torch.ones(n)
        if not fade_start:
            weight = torch.minimum(weight, d / feather)
        if not fade_end:
            weight = torch.minimum(weight, (n - d) / feather)
        weight = weight.clamp(0.0, 1.0)
        return weight * weight * (3 - 2 * weight)  # smoothstep: no visible line where the fade starts

    cols = ramp(w, touches["left"], touches["right"])
    rows = ramp(h, touches["top"], touches["bottom"])
    return rows[:, None] * cols[None, :]


def border_ring(box: CropBox, width: int):
    """(H, W) bool: the band of the crop next to its inner edges (where colour drift would show)."""
    import torch

    h, w = box.height, box.width
    width = max(1, min(width, h // 2, w // 2))
    touches = box.touches()
    ring = torch.zeros((h, w), dtype=torch.bool)
    if not touches["top"]:
        ring[:width] = True
    if not touches["bottom"]:
        ring[-width:] = True
    if not touches["left"]:
        ring[:, :width] = True
    if not touches["right"]:
        ring[:, -width:] = True
    if not ring.any():  # the crop is the whole picture: use all of it
        ring[:] = True
    return ring


class ColorMatcher:
    """Per-channel gain and offset that make a generated frame's border band look like the original's.

    'per frame (smoothed)' measures every frame and smooths the correction over time, so something
    moving through the band doesn't make the whole frame flicker. 'first frame only' measures frame 0
    (which should look like the picture) and applies that fixed correction to all frames.
    """

    def __init__(self, original_crop, ring, mode: str = COLOR_MODES[0], smoothing: float = 0.8):
        self.mode, self.ring, self.smoothing = mode, ring, smoothing
        self.target = self._stats(original_crop)
        self.correction = None

    def _stats(self, frame):
        pixels = frame[..., :3][self.ring]
        return pixels.mean(dim=0), pixels.std(dim=0)

    def _measure(self, frame):
        (t_mean, t_std), (g_mean, g_std) = self.target, self._stats(frame)
        gain = (t_std / g_std.clamp(min=1e-4)).clamp(0.8, 1.25)
        return gain, t_mean - gain * g_mean

    def __call__(self, frame):
        """frame: (H, W, 3) at crop size. Returns the corrected frame."""
        if self.mode == "off":
            return frame
        if self.correction is None:
            self.correction = self._measure(frame)
        elif self.mode != "first frame only":
            gain, offset = self._measure(frame)
            a = self.smoothing
            self.correction = (a * self.correction[0] + (1 - a) * gain, a * self.correction[1] + (1 - a) * offset)
        gain, offset = self.correction
        return (frame[..., :3] * gain + offset).clamp(0.0, 1.0)


class Compositor:
    """Pastes generated frames back into the original picture, one chunk at a time.

    Only the crop-sized area is worked on in float; the rest of each output frame is the picture.
    """

    def __init__(self, original, box: CropBox, feather: int = 32, color_mode: str = COLOR_MODES[0]):
        self.original, self.box = original[..., :3], box
        self.orig_crop = self.original[box.y:box.y + box.height, box.x:box.x + box.width]
        self.mask = feather_mask(box, feather)[..., None]
        ring = border_ring(box, max(feather, 16) * 2)
        self.color = ColorMatcher(self.orig_crop, ring, color_mode)

    def crop_frames(self, frames):
        """Generated frames (B, h, w, C) -> blended crop-sized frames (B, H, W, 3)."""
        import torch

        scaled = resize(frames[..., :3], self.box.width, self.box.height)
        out = torch.empty_like(scaled, dtype=torch.float32)  # never write into the caller's frames
        for i in range(scaled.shape[0]):
            out[i] = self.mask * self.color(scaled[i].float()) + (1 - self.mask) * self.orig_crop
        return out

    def full_frames(self, frames):
        """Generated frames -> whole pictures (B, image_h, image_w, 3)."""
        crops = self.crop_frames(frames)
        b = self.box
        out = self.original[None].repeat(crops.shape[0], 1, 1, 1)
        out[:, b.y:b.y + b.height, b.x:b.x + b.width] = crops
        return out
