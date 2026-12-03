"""VR180 to Flat (for images and loaded frames) and Batch VR180 Video to Flat (streams a video file)."""

from __future__ import annotations

from ..comfy import Progress, check_interrupted, log, torch_device
from ..core.video import VIDEO_EXTENSIONS, VideoStream
from .batch import BatchFolderNode
from .video import VIDEO_CATEGORY


def flat_inputs() -> dict:
    from ..core.vr180_flat import EYES, LAYOUTS, PROJECTIONS

    return {
        "eye": (EYES, {"default": "left", "tooltip": "Which eye becomes the flat picture. The depth is from this "
                                                     "eye's point of view too."}),
        "layout": (LAYOUTS, {"default": LAYOUTS[0],
                             "tooltip": "How the two eyes are arranged. Files named _180_LR / _LR are left | right "
                                        "side by side, _TB / _OU are over-under."}),
        "projection": (PROJECTIONS, {"default": PROJECTIONS[0],
                                     "tooltip": "half equirectangular: almost every VR180 video file (each eye "
                                                "a square, edges look stretched). fisheye: each eye is a round "
                                                "circle, as raw dual fisheye cameras record."}),
        "hfov_deg": ("FLOAT", {"default": 90.0, "min": 10.0, "max": 170.0, "step": 0.5,
                               "tooltip": "How wide the flat picture sees, in degrees. 90 is wide, 65 is like a "
                                          "phone camera. Wider than about 120 looks stretched at the sides."}),
        "yaw_deg": ("FLOAT", {"default": 0.0, "min": -90.0, "max": 90.0, "step": 0.5,
                              "tooltip": "Turn the view left (-) or right (+)."}),
        "pitch_deg": ("FLOAT", {"default": 0.0, "min": -90.0, "max": 90.0, "step": 0.5,
                                "tooltip": "Tilt the view down (-) or up (+)."}),
        "width": ("INT", {"default": 1920, "min": 64, "max": 8192, "step": 8, "tooltip": "Output width in pixels."}),
        "height": ("INT", {"default": 1080, "min": 64, "max": 8192, "step": 8,
                           "tooltip": "Output height in pixels."}),
        "estimate_depth": ("BOOLEAN", {"default": True,
                                       "tooltip": "Work out the depth by matching the two eyes. Off: only the flat "
                                                  "pictures (faster); the depth outputs are black."}),
        "ipd_mm": ("FLOAT", {"default": 64.0, "min": 1.0, "max": 1000.0, "step": 0.5,
                             "tooltip": "Distance between the camera's two lenses, in mm. Most VR180 cameras are "
                                        "60-65. Wrong here = all distances off by the same factor."}),
        "depth_resolution": ("INT", {"default": 960, "min": 128, "max": 4096, "step": 32,
                                     "tooltip": "Width the eyes are matched at. Higher = finer depth, but slower "
                                                "and much more memory (it grows with width x height x the "
                                                "disparity range)."}),
        "min_depth_m": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 100.0, "step": 0.05,
                                  "tooltip": "The nearest distance searched for. Lower finds nearer things but is "
                                             "slower and makes more mistakes."}),
        "smoothness": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1,
                                 "tooltip": "How strongly the depth is kept smooth. Higher = fewer specks, less "
                                            "detail."}),
        "temporal_smoothing": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.95, "step": 0.05,
                                         "tooltip": "Averages the depth over frames to reduce flicker in videos. 0 "
                                                    "= off."}),
        "preview_near_m": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 100.0, "step": 0.05,
                                     "tooltip": "For depth_preview: the distance shown as white."}),
        "preview_far_m": ("FLOAT", {"default": 30.0, "min": 0.5, "max": 10000.0, "step": 0.5,
                                    "tooltip": "For depth_preview: the distance shown as black (and everything "
                                               "farther)."}),
        "fisheye_fov_deg": ("FLOAT", {"default": 180.0, "min": 90.0, "max": 220.0, "step": 1.0,
                                      "tooltip": "Only for fisheye: the angle the circle covers edge to edge."}),
        "chunk_size": ("INT", {"default": 4, "min": 1, "max": 64,
                               "tooltip": "Frames worked on at once on the GPU. Lower it if you get 'out of "
                                          "memory'."}),
    }


_OUTPUTS = ("IMAGE", "IMAGE", "IMAGE", "IMAGE")
_OUTPUT_NAMES = ("image", "other_eye", "depth", "depth_preview")
_OUTPUT_TOOLTIPS = (
    "The flat picture of the chosen eye.",
    "The other eye with the same view: together with 'image' a rectified stereo pair.",
    "Depth in metres (not 0..1), from the chosen eye. Connect to Depth to VR180 Stereo's 'depth' with "
    "depth_format 'metric depth (meters)'.",
    "Depth as a grey picture, near = white, to look at or save. Linear in 1/distance between preview_near_m and "
    "preview_far_m, the same as 'disparity map, near = white' on Depth to VR180 Stereo.",
)


class FlatConverter:
    """Turns stereo frames into flat frames chunk by chunk, collecting the results on the CPU."""

    def __init__(self, keep_other_eye=True, **kw):
        from ..core import vr180_flat as vf

        self.kw = kw
        self.settings = vf.FlatSettings(eye=kw["eye"], projection=kw["projection"], layout=kw["layout"],
                                        fisheye_fov_deg=kw["fisheye_fov_deg"], hfov_deg=kw["hfov_deg"],
                                        yaw_deg=kw["yaw_deg"], pitch_deg=kw["pitch_deg"], width=kw["width"],
                                        height=kw["height"], ipd_mm=kw["ipd_mm"],
                                        depth_width=kw["depth_resolution"], min_depth_m=kw["min_depth_m"],
                                        smoothness=kw["smoothness"])
        self.with_depth = kw["estimate_depth"]
        self.keep_other_eye = keep_other_eye
        self.device = torch_device()
        self.images, self.others, self.invs, self.stats = [], [], [], []

    def add(self, frames) -> None:
        """frames: (b, H, W, C) float 0..1 or uint8 tensor on any device."""
        import torch

        from ..core import vr180_flat as vf

        frames = frames.to(self.device)
        frames = frames.float() / 255.0 if frames.dtype == torch.uint8 else frames.float()
        with torch.no_grad():
            res = vf.convert(frames, self.settings, self.with_depth)
        self.images.append(res.image.cpu())
        if self.keep_other_eye:
            self.others.append(res.other_eye.cpu())
        if res.inv_depth is not None:
            self.invs.append(res.inv_depth.cpu())
            self.stats.append(res.stats)

    def outputs(self):
        import torch

        from ..core import vr180, vr180_flat as vf

        if not self.images:
            raise ValueError("No frames to convert.")
        image = torch.cat(self.images)
        B, h, w, _ = image.shape
        other = torch.cat(self.others) if self.others else torch.zeros(1, 64, 64, 3)
        if self.invs:
            inv = vr180.temporal_smooth(torch.cat(self.invs), self.kw["temporal_smoothing"])
            depth = vf.inv_to_metric(inv, self.settings.max_depth_m)
            preview = vf.inv_to_preview(inv, self.kw["preview_near_m"], self.kw["preview_far_m"])
        else:
            inv = depth = preview = torch.zeros(B, h, w)
        # 3 identical channels as views of one, so a depth output costs a third of a picture
        as_image = lambda x: x[..., None].expand(B, h, w, 3)  # noqa: E731
        info = self.info(B, inv)
        log.info("VR180 to flat: %s", info.replace("\n", "; "))
        return (image, other, as_image(depth), as_image(preview)), info

    def info(self, frames: int, inv) -> str:
        s = self.settings
        lines = [f"{frames} frame(s), {s.width}x{s.height} at {s.hfov_deg:.1f}° wide, {s.eye} eye, "
                 f"yaw {s.yaw_deg:.1f}°, pitch {s.pitch_deg:.1f}°"]
        if self.stats:
            st = self.stats[0]
            matched = sum(x["matched_percent"] for x in self.stats) / len(self.stats)
            valid = inv[inv > 0]
            near = 1 / float(valid.max()) if valid.numel() else float("inf")
            median = 1 / float(valid.median()) if valid.numel() else float("inf")
            lines.append(f"Depth matched at {st['matching_size'][0]}x{st['matching_size'][1]}, disparity "
                         f"{st['disparity_range'][0]}..{st['disparity_range'][1]} px, {matched:.0f}% passed the "
                         f"left/right check")
            lines.append(f"Depth: nearest {near:.2f} m, median {median:.2f} m")
        return "\n".join(lines)


class PromptGenVR180ToFlat:
    DESCRIPTION = (
        "Turns VR180 stereo pictures (side by side or over-under, half equirectangular or fisheye) into a flat, "
        "normal-looking picture of one eye, plus depth worked out from the two eyes. Works on a single image or "
        "on frames. For whole VR180 video files use Batch VR180 Video to Flat, which needs far less memory."
    )
    CATEGORY = VIDEO_CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = (*_OUTPUTS, "STRING")
    RETURN_NAMES = (*_OUTPUT_NAMES, "info")
    OUTPUT_TOOLTIPS = (*_OUTPUT_TOOLTIPS, "Sizes and the depth range found. Also shown on the node.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE", {"tooltip": "One VR180 picture (e.g. from Load Image) or a batch "
                                                             "of frames."}),
                             **flat_inputs()}}

    def run(self, images, **kw):
        conv = FlatConverter(**kw)
        progress, step = Progress(images.shape[0]), max(1, kw["chunk_size"])
        for start in range(0, images.shape[0], step):
            check_interrupted()
            conv.add(images[start:start + step])
            progress.update(min(step, images.shape[0] - start))
        outputs, info = conv.outputs()
        return {"ui": {"text": [info]}, "result": (*outputs, info)}


class PromptGenBatchVR180ToFlat(BatchFolderNode):
    DESCRIPTION = (
        "Loads one VR180 video from a folder (like the Batch Video Loader) and turns it into a flat video of one "
        "eye plus depth, frame by frame as it is decoded, so the big stereo frames are never all in memory. "
        "Connect image (or depth_preview), fps and audio to Create Video and Save Video (High Quality)."
    )
    EXTENSIONS = VIDEO_EXTENSIONS
    KIND = "videos"
    DEFAULT_FOLDER = ""
    CATEGORY = VIDEO_CATEGORY
    RETURN_TYPES = (*_OUTPUTS, "FLOAT", "AUDIO", "STRING", "INT", "INT")
    RETURN_NAMES = (*_OUTPUT_NAMES, "fps", "audio", "name", "index", "total")
    OUTPUT_TOOLTIPS = (*_OUTPUT_TOOLTIPS, "Frames per second; connect to Create Video.",
                       "The sound for the loaded frames (empty if the video has none).",
                       "File name without extension; connect to the save node's filename.",
                       "Index of the loaded video.", "Number of videos in the folder.")

    @classmethod
    def INPUT_TYPES(cls):
        types = super().INPUT_TYPES()
        types["required"]["start_frame"] = ("INT", {"default": 0, "min": 0, "max": 0x7FFFFFFF,
                                                    "tooltip": "Skip this many frames at the start."})
        types["required"]["max_frames"] = ("INT", {"default": 0, "min": 0, "max": 0x7FFFFFFF,
                                                   "tooltip": "Convert at most this many frames. 0 = all."})
        types["required"].update(flat_inputs())
        types["required"]["keep_other_eye"] = ("BOOLEAN", {
            "default": False, "tooltip": "Fill the other_eye output too. Off saves memory (25 MB per 1920x1080 "
                                         "frame); other_eye is then a small black picture."})
        return types

    def load(self, path, start_frame=0, max_frames=0, keep_other_eye=False, **kw):
        import numpy as np
        import torch

        stream = VideoStream(path, start_frame, max_frames)
        conv = FlatConverter(keep_other_eye=keep_other_eye, **kw)
        progress, step, chunk, count = Progress(max(len(stream), 1)), max(1, kw["chunk_size"]), [], 0

        def flush():
            check_interrupted()
            conv.add(torch.from_numpy(np.stack(chunk)))
            progress.update(len(chunk))
            chunk.clear()

        for frame in stream:
            chunk.append(frame)
            count += 1
            if len(chunk) >= step:
                flush()
        if chunk:
            flush()
        if count == 0:
            raise ValueError(f"No frames to load from {path} (start_frame {start_frame}).")
        outputs, info = conv.outputs()
        audio_arr, rate = stream.audio(count)
        audio = {"waveform": torch.from_numpy(audio_arr)[None], "sample_rate": rate} if audio_arr is not None else None
        log.info("Converted %d frames (%.3f fps) from %s", count, stream.fps, path)
        return (*outputs, stream.fps, audio)
