"""Pieces shared by several nodes: input specs, the auto-increment base class and saving helpers."""

from __future__ import annotations

from ..comfy import log, output_dir
from ..core.filenames import display_path, save_text

NOT_SAVED = "(not saved)"

# Widget limits. ComfyUI's own seed widgets go up to SEED_MAX; INT_MAX fits every INT widget.
SEED_MAX = 0xFFFFFFFFFFFFFFFF
INT_MAX = 0x7FFFFFFF


# ---- input specs -----------------------------------------------------------------------------

def seed_input(tooltip: str | None = None) -> tuple:
    """A seed widget with ComfyUI's 'control after generate' (randomize / fixed / ...)."""
    options = {"default": 0, "min": 0, "max": SEED_MAX, "control_after_generate": True}
    if tooltip:
        options["tooltip"] = tooltip
    return ("INT", options)


def auto_increment_input(tooltip: str | None = None) -> tuple:
    options = {"default": True, "label_on": "on", "label_off": "off"}
    if tooltip:
        options["tooltip"] = tooltip
    return ("BOOLEAN", options)


def folder_input(default: str = "", tooltip: str | None = None) -> tuple:
    """A folder text box: a full path, or a folder inside ComfyUI's output folder."""
    return ("STRING", {"default": default,
                       "tooltip": tooltip or "A full path like D:\\videos, or a folder inside ComfyUI's output "
                                             "folder. Empty = the output folder itself."})


def frame_range_inputs(verb: str = "Load") -> dict:
    """start_frame and max_frames, for the nodes that read a video file."""
    return {
        "start_frame": ("INT", {"default": 0, "min": 0, "max": INT_MAX,
                                "tooltip": "Skip this many frames at the start."}),
        "max_frames": ("INT", {"default": 0, "min": 0, "max": INT_MAX,
                               "tooltip": f"{verb} at most this many frames. 0 = all."}),
    }


# ---- auto increment --------------------------------------------------------------------------

class AutoIncrementNode:
    """Base for nodes with an auto_increment switch (Counter, Paired Filenames, the batch loaders).

    With auto_increment on the node is never cached, so every queued run executes and can take
    the next number from promptgen.core.counting. The UI is sent 'next_number' to show it.
    """

    HIDDEN = {"unique_id": "UNIQUE_ID"}

    @classmethod
    def IS_CHANGED(cls, auto_increment=True, **kwargs):
        if auto_increment:
            return float("nan")  # NaN never equals itself, so ComfyUI always re-runs the node
        return cls.fixed_fingerprint(**kwargs)

    @classmethod
    def fixed_fingerprint(cls, **kwargs) -> str:
        """Cache key when auto_increment is off. Override if outside data can change."""
        return ""


# ---- loading and saving ----------------------------------------------------------------------

def load_image_tensors(path: str) -> tuple:
    """(image (1, H, W, 3), mask (1, h, w)) torch tensors for an image file, like ComfyUI's Load Image."""
    import torch  # ComfyUI always has torch; imported here so the rest can be tested without it

    from ..core.images import load_image_arrays

    rgb, mask = load_image_arrays(path)
    return torch.from_numpy(rgb)[None, ...], torch.from_numpy(mask)[None, ...]


def save_and_describe(text: str, filename_prefix: str, filename: str | None, what: str, ext: str = ".txt",
                      default_prefix: str = "promptgen/text") -> str:
    """Save text like the save nodes do and return the path to show on the node."""
    out = output_dir()
    path = save_text(text, filename_prefix, filename, out, ext, default_prefix=default_prefix)
    log.info("Saved %s to %s", what, path)
    return display_path(path, out)


def saved_file_entry(path: str) -> dict:
    """UI entry that makes ComfyUI show a file saved in the output folder on the node."""
    rel = display_path(path, output_dir()).replace("\\", "/")
    subfolder, _, filename = rel.rpartition("/")
    return {"filename": filename, "subfolder": subfolder, "type": "output"}


def depth_summary(inv) -> tuple[float, float]:
    """(nearest, median) distance in metres of an inverse depth tensor (1/metres, 0 = infinitely far)."""
    valid = inv[inv > 0]
    if not valid.numel():
        return float("inf"), float("inf")
    return 1 / float(valid.max()), 1 / float(valid.median())
