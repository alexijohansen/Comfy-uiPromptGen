"""Crop for Video and Composite Video Frames: make a video of part of a big picture (e.g. with MiniMax H3)
and put the frames back into the whole picture before Create Video encodes them."""

from __future__ import annotations

from dataclasses import dataclass

from ..comfy import VIDEO_CATEGORY, Progress, check_interrupted, log
from ..core.crop_composite import COLOR_MODES, Compositor, CropBox, box_from_mask, clamp_box, crop_image, resize
from .common import INT_MAX

CROP_TYPE = "PROMPTGEN_CROP"
CHUNK = 8


@dataclass
class CropInfo:
    """What the composite nodes need: where the crop was and the untouched picture."""
    box: CropBox
    image: object  # (H, W, 3) float tensor on the CPU


# ---- Crop for Video --------------------------------------------------------------------------

class PromptGenCropForVideo:
    DESCRIPTION = (
        "Crops part of a big picture for a video model and remembers where it came from, so Composite Video "
        "Frames can put the generated frames back. Paint a mask on the picture (Load Image's mask editor) or set "
        "x, y, width and height; a painted mask wins. The crop keeps the picture's own pixels."
    )
    CATEGORY = VIDEO_CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", CROP_TYPE, "INT", "INT", "STRING")
    RETURN_NAMES = ("crop", "crop_info", "width", "height", "info")
    OUTPUT_TOOLTIPS = ("The crop. Use it as the video's first frame.",
                       "Where the crop was. Connect to Composite Video Frames.",
                       "Width of the crop in pixels.", "Height of the crop in pixels.",
                       "The crop box. Also shown on the node.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The whole picture."}),
                "x": ("INT", {"default": 0, "min": 0, "max": INT_MAX, "tooltip": "Left edge of the crop."}),
                "y": ("INT", {"default": 0, "min": 0, "max": INT_MAX, "tooltip": "Top edge of the crop."}),
                "width": ("INT", {"default": 1344, "min": 0, "max": INT_MAX,
                                  "tooltip": "Crop width in pixels. 0 = to the right edge."}),
                "height": ("INT", {"default": 768, "min": 0, "max": INT_MAX,
                                   "tooltip": "Crop height in pixels. 0 = to the bottom edge."}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "If connected and painted, the crop is the box around the mask and x, "
                                             "y, width and height are ignored."}),
            },
        }

    def run(self, image, x, y, width, height, mask=None):
        img_h, img_w = image.shape[1], image.shape[2]
        if mask is not None:
            found = box_from_mask(mask)
            if found is not None:
                if tuple(mask.shape[-2:]) != (img_h, img_w):
                    raise ValueError(f"The mask is {mask.shape[-1]}x{mask.shape[-2]} but the picture is "
                                     f"{img_w}x{img_h}.")
                x, y, width, height = found
        box = clamp_box(img_w, img_h, x, y, width, height)
        info = box.describe()
        if image.shape[0] > 1:
            info += f" Only the first of the {image.shape[0]} pictures is used."
        log.info(info)
        crop_info = CropInfo(box, image[0, ..., :3].detach().float().cpu())
        return {"ui": {"text": [info]}, "result": (crop_image(image, box), crop_info, box.width, box.height, info)}


# ---- Composite Video Frames ------------------------------------------------------------------

def output_size(image_width: int, image_height: int, long_side: int) -> tuple[int, int]:
    """Even frame size (video encoders need it): the picture scaled down so its long side is at most
    long_side (0 = full size)."""
    scale = min(1.0, long_side / max(image_width, image_height)) if long_side > 0 else 1.0
    w, h = int(round(image_width * scale)), int(round(image_height * scale))
    return max(2, w - w % 2), max(2, h - h % 2)


class PromptGenCompositeFrames:
    DESCRIPTION = (
        "Puts the frames of a video made from a Crop for Video crop back into the whole picture: scales them to "
        "the crop's size, fades them in at the edges and matches their colour to the picture. Put it between "
        "VAE Decode and Create Video, so the frames are pasted back before the video is compressed. Every "
        "output frame is a whole picture (a 6000x4000 picture takes 290 MB per frame); output_long_side makes "
        "them smaller."
    )
    CATEGORY = VIDEO_CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("frames", "info")
    OUTPUT_TOOLTIPS = ("The whole picture with the video pasted in, one per frame. Connect to Create Video.",
                       "What was done. Also shown on the node.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE", {"tooltip": "The generated frames, from VAE Decode (before Create Video)."}),
                "crop_info": (CROP_TYPE, {"tooltip": "From Crop for Video."}),
                "feather": ("INT", {"default": 48, "min": 0, "max": 1024,
                                    "tooltip": "Width in pixels of the soft edge where the video fades into the "
                                               "picture. Sides on the picture's border are not faded."}),
                "color_match": (COLOR_MODES, {"default": COLOR_MODES[0],
                                              "tooltip": "Correct colour and brightness drift so the edge of the "
                                                         "video matches the picture. 'per frame (smoothed)' "
                                                         "follows drift over time; 'first frame only' applies one "
                                                         "fixed correction."}),
                "output_long_side": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 2,
                                             "tooltip": "Scale the output frames down so their long side is at "
                                                        "most this (saves memory; players and NVIDIA H.264 stop at "
                                                        "4096). 0 = the picture's full size."}),
            },
        }

    def run(self, frames, crop_info, feather, color_match, output_long_side=0):
        import torch

        comp = Compositor(crop_info.image, crop_info.box, feather, color_match)
        b = crop_info.box
        out_w, out_h = output_size(b.image_width, b.image_height, output_long_side)
        info = (f"Pasted {frames.shape[0]} frames ({frames.shape[2]}x{frames.shape[1]}) into a {b.width}x"
                f"{b.height} box at ({b.x}, {b.y}) of the {b.image_width}x{b.image_height} picture. Output "
                f"{out_w}x{out_h}.")
        scaled = (out_w, out_h) != (b.image_width, b.image_height)
        out = torch.empty((frames.shape[0], out_h, out_w, 3), dtype=torch.float32)
        progress = Progress(frames.shape[0])
        for start in range(0, frames.shape[0], CHUNK):
            check_interrupted()
            crops = comp.crop_frames(frames[start:start + CHUNK])
            for i in range(crops.shape[0]):
                if scaled:
                    full = crop_info.image.clone()
                    full[b.y:b.y + b.height, b.x:b.x + b.width] = crops[i]
                    out[start + i] = resize(full[None], out_w, out_h)[0]
                else:
                    out[start + i] = crop_info.image
                    out[start + i, b.y:b.y + b.height, b.x:b.x + b.width] = crops[i]
            progress.update(crops.shape[0])
        log.info(info)
        return {"ui": {"text": [info]}, "result": (out, info)}
