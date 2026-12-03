"""Load Text File and Load Image File: load one file by folder + file name (e.g. from Paired Filenames)."""

from __future__ import annotations

import os

from ..comfy import CATEGORY, output_dir
from ..core.textfiles import IMAGE_EXTENSIONS, TEXT_EXTENSIONS, file_fingerprint, read_text_file, resolve_file

IF_MISSING = ["error", "empty text"]


def _inputs() -> dict:
    return {
        "folder": ("STRING", {"default": "",
                              "tooltip": "A full path like D:\\batch\\prompts, or a folder inside ComfyUI's output "
                                         "folder. Empty = the output folder. Ignored if filename is a full path."}),
        "filename": ("STRING", {"default": "",
                                "tooltip": "File name, e.g. prompt_0001.txt (the extension may be left out), "
                                           "or a full path."}),
    }


class LoadFileNode:
    EXTENSIONS: tuple[str, ...] = ()
    CATEGORY = CATEGORY
    FUNCTION = "run"

    @classmethod
    def IS_CHANGED(cls, folder="", filename="", **kwargs):
        # Re-run when the file on disk changes, even if folder and filename stay the same.
        try:
            return file_fingerprint(resolve_file(folder, filename, output_dir(), cls.EXTENSIONS))
        except (OSError, ValueError) as e:
            return str(e)

    def find(self, folder, filename) -> str:
        return resolve_file(folder, filename, output_dir(), self.EXTENSIONS)


class PromptGenLoadTextFile(LoadFileNode):
    DESCRIPTION = (
        "Loads one text file by folder + file name, e.g. from PromptGen Paired Filenames. 'folder' is a full path "
        "or a folder inside ComfyUI's output folder. Outputs the text, the file name without extension and the "
        "full path. if_missing 'empty text' outputs '' instead of stopping when the file isn't there."
    )
    EXTENSIONS = TEXT_EXTENSIONS
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("text", "name", "path")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {**_inputs(),
                             "if_missing": (IF_MISSING, {"default": "error",
                                                         "tooltip": "error: stop the run. empty text: output ''."})}}

    def run(self, folder, filename, if_missing="error"):
        try:
            path = self.find(folder, filename)
        except FileNotFoundError as e:
            if if_missing != "empty text":
                raise
            path = str(e).removeprefix("File not found: ")
            return {"ui": {"loaded": [f"missing: {path}"]},
                    "result": ("", os.path.splitext(os.path.basename(path))[0], path)}
        return {"ui": {"loaded": [path]},
                "result": (read_text_file(path), os.path.splitext(os.path.basename(path))[0], path)}


class PromptGenLoadImageFile(LoadFileNode):
    DESCRIPTION = (
        "Loads one image (png, jpg, webp, ...) by folder + file name, e.g. from PromptGen Paired Filenames. "
        "'folder' is a full path or a folder inside ComfyUI's output folder. Outputs the image, its mask (from "
        "transparency), the file name without extension and the full path."
    )
    EXTENSIONS = IMAGE_EXTENSIONS
    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "STRING")
    RETURN_NAMES = ("image", "mask", "name", "path")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": _inputs()}

    def load(self, path: str) -> tuple:
        import torch  # ComfyUI always has torch; imported here so the rest can be tested without it

        from ..core.images import load_image_arrays

        rgb, mask = load_image_arrays(path)
        return torch.from_numpy(rgb)[None, ...], torch.from_numpy(mask)[None, ...]

    def run(self, folder, filename):
        path = self.find(folder, filename)
        image, mask = self.load(path)
        return {"ui": {"loaded": [path]},
                "result": (image, mask, os.path.splitext(os.path.basename(path))[0], path)}
