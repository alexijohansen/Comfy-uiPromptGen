"""Load Text File and Load Image File: load one file by folder + file name (e.g. from Paired Filenames)."""

from __future__ import annotations

import os

from ..comfy import CATEGORY, log, output_dir
from ..core.textfiles import (IMAGE_EXTENSIONS, TEXT_EXTENSIONS, MissingFileError, explain_error, file_fingerprint,
                              read_text_file, resolve_file)
from .batch import is_fatal
from .common import folder_input, load_image_tensors

IF_MISSING = ["error", "empty text"]


class UnreadableFileError(RuntimeError):
    """A file that exists but could not be read or decoded. path is its full path."""

    def __init__(self, path: str, reason: str):
        super().__init__(f"Could not load {path}: {reason}")
        self.path = path


def _inputs() -> dict:
    return {
        "folder": folder_input("", "A full path like D:\\batch\\prompts, or a folder inside ComfyUI's output "
                                   "folder. Empty = the output folder. Ignored if filename is a full path."),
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
            return str(e)  # the error itself is the cache key, so the node re-runs once the file appears

    def find(self, folder, filename) -> str:
        return resolve_file(folder, filename, output_dir(), self.EXTENSIONS)

    def read(self, path: str, reader, *args):
        """reader(path, *args), turning any read error into an UnreadableFileError logged to the console."""
        try:
            return reader(path, *args)
        except Exception as e:  # noqa: BLE001
            if is_fatal(e):
                raise
            error = UnreadableFileError(path, explain_error(e))
            log.error("[PromptGen] %s %s", self.__class__.__name__, error)
            raise error from e


class PromptGenLoadTextFile(LoadFileNode):
    DESCRIPTION = (
        "Loads one text file by folder + file name, e.g. from PromptGen Paired Filenames. 'folder' is a full path "
        "or a folder inside ComfyUI's output folder. Outputs the text, the file name without extension and the "
        "full path. if_missing 'empty text' outputs '' instead of stopping when the file isn't there or can't be "
        "read."
    )
    EXTENSIONS = TEXT_EXTENSIONS
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("text", "name", "path")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {**_inputs(),
                             "if_missing": (IF_MISSING, {"default": "error",
                                                         "tooltip": "When the file is missing or unreadable: "
                                                                    "error: stop the run. empty text: output ''."})}}

    def run(self, folder, filename, if_missing="error"):
        try:
            path = self.find(folder, filename)
        except MissingFileError as e:
            if if_missing != "empty text":
                raise
            path = e.path
            return {"ui": {"loaded": [f"missing: {path}"]},
                    "result": ("", os.path.splitext(os.path.basename(path))[0], path)}
        name = os.path.splitext(os.path.basename(path))[0]
        try:
            text = self.read(path, read_text_file)
        except UnreadableFileError as e:
            if if_missing != "empty text":
                raise
            return {"ui": {"loaded": [f"unreadable: {e}"]}, "result": ("", name, path)}
        return {"ui": {"loaded": [path]}, "result": (text, name, path)}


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
        return load_image_tensors(path)

    def run(self, folder, filename):
        path = self.find(folder, filename)
        image, mask = self.read(path, self.load)
        return {"ui": {"loaded": [path]},
                "result": (image, mask, os.path.splitext(os.path.basename(path))[0], path)}
