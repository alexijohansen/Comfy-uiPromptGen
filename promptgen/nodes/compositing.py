"""Color Key (solid background -> soft alpha) and Composite Image (one picture over another)."""

from __future__ import annotations

from ..comfy import IMAGE_CATEGORY, torch_device

POSITION_MAX = 16384


class PromptGenColorKey:
    DESCRIPTION = (
        "Makes a cut-out from a picture on a plain background (e.g. white): every pixel close to the key colour "
        "becomes transparent, with soft, antialiased edges. Shrink eats a few pixels into the edge to get rid of "
        "a light (or dark) fringe. Connect image and alpha to Composite Image."
    )
    CATEGORY = IMAGE_CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "MASK", "MASK")
    RETURN_NAMES = ("image", "alpha", "mask")
    OUTPUT_TOOLTIPS = (
        "The picture with the key colour taken out of its half-transparent edges (with despill on).",
        "Alpha: 1 = keep (the subject), 0 = background. Connect to Composite Image's alpha.",
        "The same, inverted (1 = background), the way Load Image gives its MASK.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "A picture (or frames) on a plain background."}),
            "key_color": ("STRING", {"default": "#ffffff",
                                     "tooltip": "The background colour to remove: #ffffff, #fff or 255,255,255. "
                                                "White by default."}),
            "tolerance": ("FLOAT", {"default": 0.04, "min": 0.0, "max": 1.0, "step": 0.01,
                                    "tooltip": "How different from the key colour a pixel may be and still be "
                                               "removed completely (0..1). 0 = only the exact colour. Raise it "
                                               "for noisy or JPEG backgrounds."}),
            "softness": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                                   "tooltip": "Above the tolerance, the alpha rises from 0 to 1 over this "
                                              "range. That's what makes the edges antialiased. 1 = fully "
                                              "unmixed (smoothest edges, but light parts of the subject turn "
                                              "see-through), 0 = hard edges."}),
            "shrink_px": ("INT", {"default": 1, "min": 0, "max": 64,
                                  "tooltip": "Pulls the edge of the cut-out in by this many pixels to get rid "
                                             "of fringes."}),
            "feather_px": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 32.0, "step": 0.1,
                                     "tooltip": "Blurs the edge of the alpha a little after shrinking, so it "
                                                "stays smooth. 0 = off."}),
            "despill": ("BOOLEAN", {"default": True,
                                    "tooltip": "Removes the key colour from the half-transparent edge pixels, so "
                                               "they don't glow white (or whatever the key is) over a dark "
                                               "background."}),
        }}

    def run(self, image, key_color, tolerance, softness, shrink_px, feather_px, despill):
        import torch

        from ..core.compositing import color_key, parse_color

        color = parse_color(key_color)
        with torch.no_grad():
            out, alpha = color_key(image.to(torch_device()).float(), color, tolerance, softness, shrink_px,
                                   feather_px, despill)
        out, alpha = out.cpu(), alpha.cpu()
        return out, alpha, 1.0 - alpha


class PromptGenCompositeImage:
    DESCRIPTION = (
        "Puts a picture (foreground) on top of another (background), using its alpha for the see-through parts. "
        "Move it with x_offset / y_offset (0, 0 = centred) and resize it with scale. The output is the size of "
        "the background; anything that sticks out is cut off."
    )
    CATEGORY = IMAGE_CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask_image", "mask")
    OUTPUT_TOOLTIPS = (
        "The background with the foreground on top.",
        "Where the foreground ended up, as a black and white picture the size of the background (white = "
        "foreground). Connect to Save Image to save it.",
        "The same as a MASK (1 = foreground), for nodes that take a mask.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        pos = {"default": 0, "min": -POSITION_MAX, "max": POSITION_MAX, "step": 1}
        return {
            "required": {
                "background": ("IMAGE", {"tooltip": "The picture underneath. Sets the output size."}),
                "foreground": ("IMAGE", {"tooltip": "The picture on top, e.g. Color Key's image."}),
                "x_offset": ("INT", {**pos, "tooltip": "Moves the foreground right (+) or left (-), in "
                                                       "background pixels. 0 = centred."}),
                "y_offset": ("INT", {**pos, "tooltip": "Moves the foreground down (+) or up (-), in background "
                                                       "pixels. 0 = centred."}),
                "scale": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 10.0, "step": 0.01,
                                    "tooltip": "Size of the foreground. 1 = its own pixel size, 0.5 = half."}),
                "opacity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                      "tooltip": "1 = solid, 0 = invisible."}),
                "invert_alpha": ("BOOLEAN", {"default": False,
                                             "tooltip": "Turn on when the mask is 1 for the background (Load "
                                                        "Image's MASK, Color Key's mask output)."}),
            },
            "optional": {
                "alpha": ("MASK", {"tooltip": "Which parts of the foreground to use: 1 = foreground, 0 = "
                                              "background shows through. Color Key's alpha. Without it the "
                                              "whole rectangle is pasted."}),
            },
        }

    def run(self, background, foreground, x_offset, y_offset, scale, opacity, invert_alpha=False, alpha=None):
        import torch

        from ..core.compositing import composite

        device = torch_device()
        if alpha is not None:
            alpha = alpha.float()
            if alpha.dim() == 2:
                alpha = alpha[None]
            if invert_alpha:
                alpha = 1.0 - alpha
            alpha = alpha.to(device)
        with torch.no_grad():
            out, mask = composite(background.to(device), foreground.to(device), alpha, x_offset, y_offset, scale,
                                  opacity, return_mask=True)
        mask = mask.cpu()
        return out.cpu(), mask[..., None].expand(*mask.shape, 3), mask


class PromptGenRefineMask:
    DESCRIPTION = (
        "Cleans up a mask's edge: shrinks it by a few pixels (gets rid of fringes and halos), then softens it. "
        "Use it on the mask of an AI background remover (e.g. RMBG) or of Color Key before Composite Image."
    )
    CATEGORY = IMAGE_CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    OUTPUT_TOOLTIPS = ("The refined mask, the same way round as the input (unless invert is on).",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mask": ("MASK", {"tooltip": "A mask where 1 = the subject (e.g. RMBG's MASK, Color Key's alpha)."}),
            "shrink_px": ("INT", {"default": 2, "min": 0, "max": 64,
                                  "tooltip": "Pulls the edge in by this many pixels to remove fringes."}),
            "feather_px": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 32.0, "step": 0.1,
                                     "tooltip": "Softens the edge after shrinking. 0 = off."}),
            "invert": ("BOOLEAN", {"default": False,
                                   "tooltip": "Turn on when the input is 1 for the background (Load Image's MASK). "
                                              "The output is then 1 for the subject."}),
        }}

    def run(self, mask, shrink_px, feather_px, invert=False):
        import torch

        from ..core.compositing import blur_alpha, shrink_alpha

        m = mask.float()
        if m.dim() == 2:
            m = m[None]
        if invert:
            m = 1.0 - m
        with torch.no_grad():
            out = blur_alpha(shrink_alpha(m.to(torch_device()), shrink_px), feather_px)
        return (out.clamp(0, 1).cpu(),)
