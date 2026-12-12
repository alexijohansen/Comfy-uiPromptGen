"""Batch Text / Image Loader: load the next file from a folder on every run. Random Image Loader: a random one.

BatchFolderNode is also the base of the video loaders in video.py and vr180_flat.py.
"""

from __future__ import annotations

import os
import random

from ..comfy import CATEGORY, log, output_dir
from ..core.counting import batch_position, shuffled_order, take_number, used_files
from ..core.textfiles import (IMAGE_EXTENSIONS, TEXT_EXTENSIONS, explain_error, folder_fingerprint,
                              folder_unreachable_message, list_files, read_text_file, resolve_folder)
from .common import (INT_MAX, SEED_MAX, AutoIncrementNode, auto_increment_input, folder_input, load_image_tensors,
                     seed_input)

WHEN_DONE = ["stop", "start over"]

# A run skips at most this many unreadable files in a row before it gives up (a dead drive fails every file).
MAX_SKIPPED = 25


class NoLoadableFileError(RuntimeError):
    """Every file a batch loader tried in one run failed to load."""


def is_fatal(e: BaseException) -> bool:
    """Errors that must stop the run instead of skipping to the next file: Cancel and out of memory."""
    if isinstance(e, MemoryError):
        return True
    return type(e).__name__ in ("InterruptProcessingException", "OutOfMemoryError")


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

        widget_index = index
        index = take_number((self.KIND, unique_id), widget_index, auto_increment)
        skipped: list[str] = []
        while True:
            try:
                position, next_index = batch_position(index, total, when_done)
            except RuntimeError as e:
                if skipped:
                    raise NoLoadableFileError(self._gave_up(path, skipped, "there are no more files after them "
                                                            "(when_done is 'stop')")) from e
                raise RuntimeError(f"{e} Folder: {path}") from e
            if random_order:
                # Walk the folder in a shuffled order (a new one each pass); index still counts 0, 1, 2 ...
                position = shuffled_order(total, random_seed, cycle=index // total)[position]
            fname = files[position]
            file_path = os.path.join(path, fname)
            try:
                outputs = self.load(file_path, **options)
                break
            except Exception as e:  # noqa: BLE001 - any broken file is skipped, see is_fatal for the exceptions
                if is_fatal(e):
                    raise
                reason = explain_error(e)
                log.error("[PromptGen] %s could not load %s: %s. Skipping to the next file.",
                          self.__class__.__name__, file_path, reason)
                skipped.append(f"{fname}: {reason}")
            if not os.path.isdir(path):
                log.error("[PromptGen] %s", folder_unreachable_message(path))
                raise NoLoadableFileError(self._gave_up(path, skipped, folder_unreachable_message(path)))
            if len(skipped) >= min(total, MAX_SKIPPED):
                hint = ("every file in the folder failed" if len(skipped) >= total else
                        f"{len(skipped)} files in a row failed, so the drive may be failing or disconnected")
                raise NoLoadableFileError(self._gave_up(path, skipped, hint))
            # Move on to the next file. With auto_increment the counter moves too, so the next run doesn't
            # load the same file again.
            index = take_number((self.KIND, unique_id), widget_index, True) if auto_increment else index + 1

        loaded = [f"{index % total + 1}/{total}: {fname}"]
        if skipped:
            loaded.append(f"Skipped {len(skipped)} unreadable file(s): " + "; ".join(skipped))
        return {
            "ui": {"next_number": [next_index if auto_increment else widget_index],
                   "loaded": loaded},
            "result": (*outputs, os.path.splitext(fname)[0], index % total, total),
        }

    def _gave_up(self, path: str, skipped: list[str], why: str) -> str:
        message = (f"{self.__class__.__name__}: could not load any file in {path}; {why}. "
                   f"Tried: " + "; ".join(skipped))
        log.error("[PromptGen] %s", message)
        return message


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


class PromptGenRandomImage:
    """Random Image Loader: a random image from a folder on every run, picked by a seed."""

    DESCRIPTION = (
        "Loads a random image (png, jpg, webp, ...) from a folder. With no_repeats on, every image is used once "
        "before any image comes again; then a new round starts. With the seed's 'control after generate' on "
        "randomize, every run picks a new random image; with no_repeats off and the seed on fixed, the same "
        "image again. 'folder' is a full path or a folder inside ComfyUI's output folder. Unreadable files are "
        "skipped. Outputs the image, its mask (from transparency) and the file name without extension."
    )
    EXTENSIONS = IMAGE_EXTENSIONS
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "INT", "INT")
    RETURN_NAMES = ("image", "mask", "name", "index", "total")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder": folder_input(),
                "seed": seed_input("Picks the image. Set 'control after generate' to randomize for a new random "
                                   "image every run, or fixed to load the same one again (with no_repeats off)."),
                # Last, so workflows saved before this input existed keep their widget values in place.
                "no_repeats": ("BOOLEAN", {
                    "default": True, "label_on": "on", "label_off": "off",
                    "tooltip": "On: every image is used once before any image comes again, then a new round "
                               "starts. Remembered until ComfyUI restarts or the folder changes. Off: every run "
                               "is an independent random pick, so images can repeat."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, folder="", seed=0, no_repeats=True, **kwargs):
        if no_repeats:
            return float("nan")  # always run: every run must move on to an unused image
        # A new seed, or files added to / removed from the folder, make the node run again.
        files = folder_fingerprint(resolve_folder(folder, output_dir()), cls.EXTENSIONS)
        return f"{seed}|{files}"

    def load(self, path: str) -> tuple:
        return load_image_tensors(path)

    def run(self, folder, seed, no_repeats=True, unique_id=None):
        path = resolve_folder(folder, output_dir())
        files = list_files(path, self.EXTENSIONS)
        total = len(files)
        if total == 0:
            raise FileNotFoundError(f"No {'/'.join(self.EXTENSIONS)} files in {path}")

        if no_repeats:
            used = used_files(("random_image", unique_id), path)
            used &= set(files)  # forget files that were removed from the folder
            if len(used) >= total:
                used.clear()  # every image was used: a new round
            fresh = [f for f in files if f not in used]
            # The unused images first; the used ones are only a fallback if none of the unused can be read.
            candidates = (_shuffled(fresh, f"{seed}:{len(used)}") +
                          _shuffled([f for f in files if f in used], f"{seed}:{len(used)}:used"))
        else:
            used = None
            candidates = [files[i] for i in shuffled_order(total, seed)]

        skipped: list[str] = []
        failed: list[str] = []
        for fname in candidates:
            file_path = os.path.join(path, fname)
            try:
                outputs = self.load(file_path)
                break
            except Exception as e:  # noqa: BLE001 - any broken file is skipped, see is_fatal for the exceptions
                if is_fatal(e):
                    raise
                reason = explain_error(e)
                log.error("[PromptGen] %s could not load %s: %s. Trying another random file.",
                          self.__class__.__name__, file_path, reason)
                skipped.append(f"{fname}: {reason}")
                failed.append(fname)
            if not os.path.isdir(path):
                raise NoLoadableFileError(self._gave_up(path, skipped, folder_unreachable_message(path)))
            if len(skipped) >= min(total, MAX_SKIPPED):
                hint = ("every file in the folder failed" if len(skipped) >= total else
                        f"{len(skipped)} files in a row failed, so the drive may be failing or disconnected")
                raise NoLoadableFileError(self._gave_up(path, skipped, hint))

        position = files.index(fname)
        loaded = [f"{position + 1}/{total}: {fname}"]
        if used is not None:
            if fname in used:
                used.clear()  # all unused images were unreadable: start a new round with this one
            used.add(fname)
            used.update(failed)  # don't try unreadable files again this round
            loaded[0] += f" ({len(used)} of {total} used this round)"
        if skipped:
            loaded.append(f"Skipped {len(skipped)} unreadable file(s): " + "; ".join(skipped))
        return {"ui": {"loaded": loaded},
                "result": (*outputs, os.path.splitext(fname)[0], position, total)}

    _gave_up = BatchFolderNode._gave_up


def _shuffled(items: list[str], seed: str) -> list[str]:
    """items in a random but repeatable order for the seed."""
    items = list(items)
    random.Random(seed).shuffle(items)
    return items
