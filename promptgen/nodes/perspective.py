"""Trapezium Warp: fake a change of perspective by making the top and bottom of a picture different widths."""

from __future__ import annotations

from ..comfy import IMAGE_CATEGORY, Progress, check_interrupted, torch_device
from ..core.perspective import INTERPOLATIONS

CHUNK = 16


class PromptGenTrapeziumWarp:
    DESCRIPTION = (
        "Fakes a change of perspective: squeezes or stretches the picture into a trapezium. Set how wide the top "
        "and the bottom should be, in % of the picture. Top 120 / bottom 100 looks like looking down on the "
        "scene, top 80 / bottom 100 like looking up. Over 100% crops the sides there; under 100% fills the gap "
        "with the colours of the picture's edges. The size stays the same. Works on single images and frames."
    )
    CATEGORY = IMAGE_CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("The warped picture, the same size as the input.",)

    @classmethod
    def INPUT_TYPES(cls):
        width = {"default": 100.0, "min": 10.0, "max": 400.0, "step": 1.0}
        return {"required": {
            "image": ("IMAGE", {"tooltip": "A picture (e.g. from Load Image) or a batch of frames."}),
            "top_width_percent": ("FLOAT", {**width, "tooltip": "Width of the top edge in % of the picture. Over "
                                                                "100 = wider (crops the sides), under 100 = "
                                                                "narrower (sides filled with edge colours)."}),
            "bottom_width_percent": ("FLOAT", {**width, "tooltip": "Width of the bottom edge in % of the "
                                                                   "picture."}),
            "true_perspective": ("BOOLEAN", {"default": False,
                                             "tooltip": "Off: every row keeps its height, the width changes "
                                                        "evenly from top to bottom. On: like a really tilted "
                                                        "plane, rows bunch up towards the narrow edge."}),
            "interpolation": (list(INTERPOLATIONS), {"default": INTERPOLATIONS[0],
                                               "tooltip": "bilinear: smooth (default). bicubic: a bit sharper. "
                                                          "nearest: hard pixels, for pixel art or masks."}),
        }}

    def run(self, image, top_width_percent, bottom_width_percent, true_perspective=False,
            interpolation="bilinear"):
        import torch

        from ..core.perspective import warp_trapezium

        device, total = torch_device(), image.shape[0]
        progress, parts = Progress(total), []
        for start in range(0, total, CHUNK):
            check_interrupted()
            chunk = image[start:start + CHUNK].to(device)
            with torch.no_grad():
                parts.append(warp_trapezium(chunk, top_width_percent, bottom_width_percent, true_perspective,
                                            interpolation).cpu())
            progress.update(len(chunk))
        return (torch.cat(parts),)
