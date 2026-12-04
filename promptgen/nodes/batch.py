"""Batch Text Loader and Batch Image Loader: load the next file from a folder on every run.

BatchFolderNode is also the base of the video loaders in video.py and vr180_flat.py.
"""

from __future__ import annotations

import os

from ..comfy import CATEGORY, output_dir
from ..core.counting import batch_position, shuffled_order, take_number
from ..core.textfiles import (IMAGE_EXTENSIONS, TEXT_EXTENSIONS, folder_fingerprint, list_files,
                              read_text_file, resolve_folder)
from .common import INT_MAX, SEED_MAX, AutoIncrementNode, auto_increment_input, folder_input, load_image_tensors

WHEN_DONE = ["stop", "start over"]


class BatchFolderNode(AutoIncrementNode):
    """Shared inputs and stepping logic. Subclasses set EXTENSIONS, KIND and implement load()."""

    EXTENSIONS: tuple[str, ...] = ()
    KIND = ""            # "text" or "images": also used by the "Queue all" button
    DEFAULT_FOLDER = ""
    RANDOM_ORDER = False  # adds random_order + random_seed inputs
    QUEUE_RANGE = False   # adds queue_from + queue_to inputs for the "Queue range" button (js/queue_range.js)
    CATEGORY = CATEGORY
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        types = {
            "required": {
                "folder": folder_input(cls.DEFAULT_FOLDER),
                "index": ("INT", {"default": 0, "min": 0, "max": INT_MAX,
                                  "tooltip": "Which file to load: 0 is the first (sorted by name)."}),
                "auto_increment": auto_increment_input("On: every run loads the next file. Off: the same file "
                                                       "every run."),
                "when_done": (WHEN_DONE, {"default": "stop",
                                          "tooltip": "After the last file: stop with a message, or start over at "
                                                     "the first file."}),
            },
            "hidden": cls.HIDDEN,
        }
        if cls.RANDOM_ORDER:
            types["required"]["random_order"] = (
                "BOOLEAN", {"default": False, "label_on": "on", "label_off": "off",
                            "tooltip": "On: go through the files in a shuffled order, each file once per pass."})
            types["required"]["random_seed"] = ("INT", {
                "default": 0, "min": 0, "max": SEED_MAX,
                "tooltip": "Picks the shuffled order. Same seed = same order; change it for a new order."})
        if cls.QUEUE_RANGE:
            # Last, so workflows saved before these inputs existed keep their widget values in place.
            types["required"]["queue_from"] = ("INT", {
                "default": 0, "min": 0, "max": INT_MAX,
                "tooltip": "First index the 'Queue range' button queues (0 is the first file, like index)."})
            types["required"]["queue_to"] = ("INT", {
                "default": 9, "min": 0, "max": INT_MAX,
                "tooltip": "Last index the 'Queue range' button queues (included)."})
        return types

    @classmethod
    def fixed_fingerprint(cls, folder="", index=0, random_order=False, random_seed=0, **kwargs):
        # queue_from / queue_to only matter to the button, so they are left out of the cache key.
        # Same index, but the folder's files may have changed.
        files = folder_fingerprint(resolve_folder(folder, output_dir()), cls.EXTENSIONS)
        return f"{index}|{random_order}|{random_seed}|{files}"

    def load(self, path: str, **options) -> tuple:
        """Outputs for one file (before name, index and total). options: a subclass's extra inputs."""
        raise NotImplementedError

    def run(self, folder, index, auto_increment, when_done, unique_id=None,
            random_order=False, random_seed=0, queue_from=0, queue_to=0, **options):
        # queue_from / queue_to are only read by the "Queue range" button in the browser.
        path = resolve_folder(folder, output_dir())
        files = list_files(path, self.EXTENSIONS)
        total = len(files)
        if total == 0:
            raise FileNotFoundError(f"No {'/'.join(self.EXTENSIONS)} files in {path}")

        index = take_number((self.KIND, unique_id), index, auto_increment)
        try:
            position, next_index = batch_position(index, total, when_done)
        except RuntimeError as e:
            raise RuntimeError(f"{e} Folder: {path}") from e

        if random_order:
            # Walk the folder in a shuffled order (a new one each pass); index still counts 0, 1, 2 ...
            position = shuffled_order(total, random_seed, cycle=index // total)[position]
        fname = files[position]
        outputs = self.load(os.path.join(path, fname), **options)
        return {
            "ui": {"next_number": [next_index if auto_increment else index],
                   "loaded": [f"{index % total + 1}/{total}: {fname}"]},
            "result": (*outputs, os.path.splitext(fname)[0], index % total, total),
        }


class PromptGenBatchText(BatchFolderNode):
    DESCRIPTION = (
        "Loads one .txt file from a folder (sorted by name, index 0 is the first). With auto_increment on, "
        "each run loads the next file. 'folder' is a full path or a folder inside ComfyUI's output folder. "
        "Outputs the text and the file name without .txt."
    )
    EXTENSIONS = TEXT_EXTENSIONS
    KIND = "text"
    DEFAULT_FOLDER = "promptgen"
    RETURN_TYPES = ("STRING", "STRING", "INT", "INT")
    RETURN_NAMES = ("text", "name", "index", "total")

    def load(self, path):
        return (read_text_file(path),)


class PromptGenBatchImage(BatchFolderNode):
    DESCRIPTION = (
        "Loads one image (png, jpg, webp, ...) from a folder (sorted by name, index 0 is the first). With "
        "auto_increment on, each run loads the next image. With random_order on, the images come in a shuffled "
        "order (each once per pass; random_seed picks the order). The 'Queue range' button queues one run for every "
        "index from queue_from to queue_to. 'folder' is a full path or a folder inside ComfyUI's "
        "output folder. Outputs the image, its mask (from transparency) and the file name without extension."
    )
    EXTENSIONS = IMAGE_EXTENSIONS
    KIND = "images"
    DEFAULT_FOLDER = ""
    RANDOM_ORDER = True
    QUEUE_RANGE = True
    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "INT", "INT")
    RETURN_NAMES = ("image", "mask", "name", "index", "total")

    def load(self, path):
        return load_image_tensors(path)
