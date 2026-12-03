"""Paired Filenames: two file names (e.g. a prompt .txt and its image) that share one counter."""

from __future__ import annotations

import os

from ..comfy import CATEGORY, output_dir
from ..core.counting import take_number
from ..core.filenames import numbered_filename
from ..core.textfiles import resolve_folder
from .common import AutoIncrementNode, auto_increment_input

MAX_NUMBER = 0x7FFFFFFF


def _folder_input(default: str, which: str) -> tuple:
    return ("STRING", {"default": default,
                       "tooltip": f"Folder of file {which}: a full path like D:\\batch\\prompts, or a folder inside "
                                  "ComfyUI's output folder. Empty = the output folder itself."})


class PromptGenPairedFilenames(AutoIncrementNode):
    DESCRIPTION = (
        "Makes two file names that share one number, e.g. prompts/prompt_0001.txt and images/image_0001.png. "
        "Each has its own folder, prefix and extension. With auto_increment on, the number goes up by 1 every run. "
        "The 'Queue range' button queues one run for every number from queue_from to queue_to. "
        "Connect folder + filename to PromptGen Load Text File / Load Image File, or use the full paths."
    )
    CATEGORY = CATEGORY
    RETURN_TYPES = ("INT", "STRING", "STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("number", "folder_a", "filename_a", "path_a", "folder_b", "filename_b", "path_b")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "current_number": ("INT", {"default": 1, "min": 0, "max": MAX_NUMBER,
                                           "tooltip": "The number used on the next run."}),
                "auto_increment": (auto_increment_input()[0],
                                   {**auto_increment_input()[1],
                                    "tooltip": "On: every run uses the next number. Off: the same number every run."}),
                "digits": ("INT", {"default": 4, "min": 1, "max": 12,
                                   "tooltip": "Zero padding: 4 gives 0001, 0002, ..."}),
                "folder_a": _folder_input("promptgen/prompts", "a"),
                "prefix_a": ("STRING", {"default": "prompt", "tooltip": "Name before the number. Empty = number only."}),
                "extension_a": ("STRING", {"default": ".txt", "tooltip": "e.g. .txt (the dot is optional)."}),
                "folder_b": _folder_input("promptgen/images", "b"),
                "prefix_b": ("STRING", {"default": "image", "tooltip": "Name before the number. Empty = number only."}),
                "extension_b": ("STRING", {"default": ".png", "tooltip": "e.g. .png or .jpg (the dot is optional)."}),
                "queue_from": ("INT", {"default": 1, "min": 0, "max": MAX_NUMBER,
                                       "tooltip": "First number the 'Queue range' button queues."}),
                "queue_to": ("INT", {"default": 10, "min": 0, "max": MAX_NUMBER,
                                     "tooltip": "Last number the 'Queue range' button queues (included)."}),
            },
            "hidden": cls.HIDDEN,
        }

    def run(self, current_number, auto_increment, digits, folder_a, prefix_a, extension_a,
            folder_b, prefix_b, extension_b, queue_from=1, queue_to=10, unique_id=None):
        n = take_number(("paired", unique_id), current_number, auto_increment)
        out = output_dir()
        results = []
        for folder, prefix, ext in ((folder_a, prefix_a, extension_a), (folder_b, prefix_b, extension_b)):
            path = resolve_folder(folder, out)
            name = numbered_filename(prefix, n, digits, ext)
            results += [path, name, os.path.join(path, name)]
        return {
            "ui": {"next_number": [n + 1 if auto_increment else n],
                   "text": [f"{results[1]}\n{results[4]}"]},
            "result": (n, *results),
        }
