"""Crop for Video, Composite Video Frames and Composite & Save Video: make a video of part of a big picture
(e.g. with MiniMax H3) and put the result back into the whole picture before it is encoded."""

from __future__ import annotations

from dataclasses import dataclass

from ..comfy import VIDEO_CATEGORY, Progress, check_interrupted, log, output_dir
from ..core.crop_composite import (ASPECT_RATIOS, COLOR_MODES, Compositor, CropBox, box_from_mask, crop_for_model,
                                   fit_crop, parse_aspect, resize)
from ..core.filenames import unique_file_path
from ..core.video import VideoWriter, float_to_ints
from .common import INT_MAX
from .video import _audio_arrays, _preview, _settings, encoder_inputs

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
        "Frames / Composite & Save Video can put the generated frames back. Draw a mask on the picture (Load "
        "Image's mask editor) or set x, y, width and height. The box is widened a little so its shape matches "
        "the output width x height (multiples of 32), because MiniMax H3 stretches its first frame to fit. "
        "Connect width and height to the video model."
    )
    CATEGORY = VIDEO_CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", CROP_TYPE, "INT", "INT", "STRING")
    RETURN_NAMES = ("crop", "crop_info", "width", "height", "info")
    OUTPUT_TOOLTIPS = ("The crop, scaled to width x height. Use it as the video's first frame.",
                       "Where the crop was. Connect to Composite Video Frames or Composite & Save Video.",
                       "Width for the video model.", "Height for the video model.",
                       "The crop box and sizes. Also shown on the node.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The whole picture."}),
                "x": ("INT", {"default": 0, "min": 0, "max": INT_MAX, "tooltip": "Left edge of the crop."}),
                "y": ("INT", {"default": 0, "min": 0, "max": INT_MAX, "tooltip": "Top edge of the crop."}),
                "width": ("INT", {"default": 1344, "min": 0, "max": INT_MAX,
                                  "tooltip": "Crop width in the picture's pixels. 0 = to the right edge."}),
                "height": ("INT", {"default": 768, "min": 0, "max": INT_MAX,
                                   "tooltip": "Crop height in the picture's pixels. 0 = to the bottom edge."}),
                "long_side": ("INT", {"default": 1344, "min": 0, "max": 8192, "step": 32,
                                      "tooltip": "Long side of the video the model makes. 0 = the crop's own size "
                                                 "(rounded to the multiple)."}),
                "multiple": ("INT", {"default": 32, "min": 2, "max": 256, "step": 2,
                                     "tooltip": "Width and height are rounded to this. MiniMax H3 needs 32."}),
                "aspect_ratio": (ASPECT_RATIOS, {"default": "free",
                                                 "tooltip": "free = the crop's own shape. Pick a shape when the "
                                                            "video model only takes presets (e.g. the MiniMax H3 "
                                                            "API node): set the same one there."}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "If connected and painted, the crop is the box around the mask "
                                             "(plus padding) and x, y, width and height are ignored."}),
                "padding": ("INT", {"default": 64, "min": 0, "max": INT_MAX,
                                    "tooltip": "Extra pixels around the mask."}),
            },
        }

    def run(self, image, x, y, width, height, long_side, multiple, aspect_ratio="free", mask=None, padding=64):
        img_h, img_w = image.shape[1], image.shape[2]
        if mask is not None:
            found = box_from_mask(mask, padding)
            if found is not None:
                if tuple(mask.shape[-2:]) != (img_h, img_w):
                    raise ValueError(f"The mask is {mask.shape[-1]}x{mask.shape[-2]} but the picture is "
                                     f"{img_w}x{img_h}.")
                x, y, width, height = found
        box = fit_crop(img_w, img_h, x, y, width, height, long_side, multiple, parse_aspect(aspect_ratio))
        crop = crop_for_model(image, box)
        info = box.describe()
        if image.shape[0] > 1:
            info += f" Only the first of the {image.shape[0]} pictures is used."
        log.info(info)
        crop_info = CropInfo(box, image[0, ..., :3].detach().float().cpu())
        return {"ui": {"text": [info]}, "result": (crop, crop_info, box.gen_width, box.gen_height, info)}


# ---- shared by the two composite nodes -------------------------------------------------------

def _composite_inputs() -> dict:
    return {
        "crop_info": (CROP_TYPE, {"tooltip": "From Crop for Video."}),
        "feather": ("INT", {"default": 48, "min": 0, "max": 1024,
                            "tooltip": "Width in pixels of the soft edge where the video fades into the picture. "
                                       "Sides on the picture's border are not faded."}),
        "color_match": (COLOR_MODES, {"default": COLOR_MODES[0],
                                      "tooltip": "Correct colour and brightness drift so the edge of the video "
                                                 "matches the picture. 'per frame (smoothed)' follows drift over "
                                                 "time; 'first frame only' applies one fixed correction."}),
    }


def _frames_optional() -> dict:
    return {
        "frames": ("IMAGE", {"tooltip": "The generated frames (e.g. from VAE Decode)."}),
        "video": ("VIDEO", {"tooltip": "Or a VIDEO (e.g. from the MiniMax API nodes). Its fps and sound are used "
                                       "too."}),
    }


def _get_frames(frames, video):
    """(frames, fps or None, audio or None) from the IMAGE or VIDEO input."""
    if video is not None:
        c = video.get_components()
        return c.images, float(c.frame_rate), c.audio
    if frames is None:
        raise ValueError("Connect either frames (IMAGE) or video (VIDEO).")
    return frames, None, None


def _start(crop_info, frames, feather, color_match) -> tuple[Compositor, str]:
    comp = Compositor(crop_info.image, crop_info.box, feather, color_match)
    b = crop_info.box
    info = (f"Pasted {frames.shape[0]} frames ({frames.shape[2]}x{frames.shape[1]}) into a {b.width}x{b.height} "
            f"box at ({b.x}, {b.y}) of the {b.image_width}x{b.image_height} picture.")
    warning = comp.aspect_warning(frames)
    if warning:
        log.warning(warning)
        info += " " + warning
    return comp, info


# ---- Composite Video Frames ------------------------------------------------------------------

class PromptGenCompositeFrames:
    DESCRIPTION = (
        "Puts the frames of a video made from a Crop for Video crop back into the whole picture: scales them to "
        "the crop's size, fades them in at the edges and matches their colour to the picture. Outputs whole "
        "pictures as frames. These are big (a 6000x4000 picture takes 290 MB per frame), so for long videos of "
        "big pictures use Composite & Save Video, which never holds more than a few at a time."
    )
    CATEGORY = VIDEO_CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("frames", "info")
    OUTPUT_TOOLTIPS = ("The whole picture with the video pasted in, one per frame.", "What was done.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": _composite_inputs(), "optional": _frames_optional()}

    def run(self, crop_info, feather, color_match, frames=None, video=None):
        import torch

        frames, _, _ = _get_frames(frames, video)
        comp, info = _start(crop_info, frames, feather, color_match)
        b = crop_info.box
        out = torch.empty((frames.shape[0], b.image_height, b.image_width, 3), dtype=torch.float32)
        progress = Progress(frames.shape[0])
        for start in range(0, frames.shape[0], CHUNK):
            check_interrupted()
            chunk = comp.crop_frames(frames[start:start + CHUNK])
            out[start:start + chunk.shape[0]] = crop_info.image
            out[start:start + chunk.shape[0], b.y:b.y + b.height, b.x:b.x + b.width] = chunk
            progress.update(chunk.shape[0])
        return {"ui": {"text": [info]}, "result": (out, info)}


# ---- Composite & Save Video ------------------------------------------------------------------

def output_size(image_width: int, image_height: int, long_side: int) -> tuple[int, int]:
    """Even video size, the picture scaled down so its long side is at most long_side (0 = full size)."""
    scale = min(1.0, long_side / max(image_width, image_height)) if long_side > 0 else 1.0
    w, h = int(round(image_width * scale)), int(round(image_height * scale))
    return max(2, w - w % 2), max(2, h - h % 2)


class PromptGenCompositeSaveVideo:
    DESCRIPTION = (
        "Puts the frames of a video made from a Crop for Video crop back into the whole picture and saves the "
        "result as a video, a few frames at a time, so even very big pictures need little memory. Same quality "
        "settings as Save Video (High Quality). Use output_long_side to make the video smaller than the picture "
        "(players and NVIDIA H.264 stop at 4096 pixels)."
    )
    CATEGORY = VIDEO_CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("info",)
    OUTPUT_TOOLTIPS = ("Where the video was saved and what was done.",)
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                **_composite_inputs(),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001,
                                  "tooltip": "MiniMax H3 makes 24 fps. Ignored when a VIDEO is connected."}),
                "output_long_side": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 2,
                                             "tooltip": "Scale the whole video down so its long side is at most "
                                                        "this. 0 = the picture's full size."}),
                "filename_prefix": ("STRING", {"default": "video/ComfyUI",
                                               "tooltip": "Folder and/or prefix inside the output folder."}),
                **encoder_inputs(),
            },
            "optional": {
                **_frames_optional(),
                "audio": ("AUDIO", {"tooltip": "Sound for the video. A connected VIDEO's own sound is used if "
                                               "this is not connected."}),
                "filename": ("STRING", {"forceInput": True, "tooltip": "e.g. the name from a batch loader."}),
            },
        }

    def run(self, crop_info, feather, color_match, fps, output_long_side, filename_prefix, frames=None,
            video=None, audio=None, filename=None, **kw):
        settings = _settings(kw)
        frames, video_fps, video_audio = _get_frames(frames, video)
        fps = video_fps or fps
        comp, info = _start(crop_info, frames, feather, color_match)
        b = crop_info.box
        out_w, out_h = output_size(b.image_width, b.image_height, output_long_side)
        full_size = (out_w, out_h) == (b.image_width - b.image_width % 2, b.image_height - b.image_height % 2)
        hbd = settings.high_bit_depth
        base = float_to_ints(crop_info.image[None], hbd)[0] if full_size else None
        sound, rate = _audio_arrays(audio if audio is not None else video_audio, frames.shape[0], fps)
        path = unique_file_path(filename_prefix, filename, output_dir(), f".{settings.container}",
                                default_prefix="video/ComfyUI")
        progress = Progress(frames.shape[0])
        with VideoWriter(path, out_w, out_h, fps, settings, sound, rate) as writer:
            for start in range(0, frames.shape[0], CHUNK):
                check_interrupted()
                crops = comp.crop_frames(frames[start:start + CHUNK])
                if full_size:  # paste ints into a copy of the picture: no full-size float frames at all
                    crop_ints = float_to_ints(crops, hbd)
                    for i in range(crop_ints.shape[0]):
                        frame = base.copy()
                        frame[b.y:b.y + b.height, b.x:b.x + b.width] = crop_ints[i]
                        writer.write(frame[None, :out_h, :out_w])
                else:
                    for i in range(crops.shape[0]):
                        frame = crop_info.image.clone()
                        frame[b.y:b.y + b.height, b.x:b.x + b.width] = crops[i]
                        writer.write_float(resize(frame[None], out_w, out_h))
                progress.update(crops.shape[0])
        info += f" Saved {out_w}x{out_h} at {fps:g} fps to {path}"
        log.info(info)
        return {"ui": {**_preview(path), "text": [info]}, "result": (info,)}
