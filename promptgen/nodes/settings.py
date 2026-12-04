"""Save Settings, Load Settings and Get Setting."""

from __future__ import annotations

import os

from ..comfy import CATEGORY, output_dir, sampler_types
from ..core.settings import (LOAD_DEFAULTS, SETTINGS_EXTENSIONS, collect_settings, get_value, loaded_values,
                             parse_settings, settings_json, to_number)
from ..core.textfiles import file_fingerprint, list_files, read_text_file, resolve_file
from .batch import BatchFolderNode
from .common import save_and_describe


class PromptGenSaveSettings:
    DESCRIPTION = (
        "Saves the positive and negative prompt, the settings of every KSampler in this run (seed, steps, cfg, "
        "sampler, scheduler, denoise), the models, the LoRAs and the image resolution to a .json file. Connect the "
        "decoded image so it runs after the image is made and records the real size. filename / filename_prefix work "
        "like Show / Save Text."
    )
    CATEGORY = CATEGORY
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("json",)
    FUNCTION = "run"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"filename_prefix": ("STRING", {"default": "promptgen/settings"})},
            "optional": {
                "image": ("IMAGE",),
                "filename": ("STRING", {"forceInput": True}),
                # Text boxes you can type in, or connect any STRING output to (the box then hides).
                "positive_prompt": ("STRING", {"multiline": True, "default": ""}),
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
            },
            "hidden": {"prompt": "PROMPT"},
        }

    def run(self, filename_prefix, image=None, filename=None, positive_prompt=None, negative_prompt=None,
            prompt=None):
        settings = collect_settings(
            prompt,
            tuple(image.shape) if image is not None else None,
            positive_prompt or None,  # empty box -> null in the JSON
            negative_prompt or None,
        )
        text = settings_json(settings)
        saved = save_and_describe(text, filename_prefix, filename, "settings", ext=".json",
                                  default_prefix="promptgen/settings")
        return {"ui": {"text": [text], "saved_file": [saved]}, "result": (text,)}


SAMPLER_TYPE, SCHEDULER_TYPE = sampler_types()


class PromptGenLoadSettings(BatchFolderNode):
    DESCRIPTION = (
        "Loads a settings .json saved by PromptGen Save Settings and outputs the prompts, seed, steps, cfg, sampler, "
        "scheduler, denoise, width, height and model, ready to connect to CLIP Text Encode, KSampler and Empty "
        "Latent Image. Loads the file at 'index' in the folder (sorted by name), or the file named in 'filename'. "
        "With auto_increment on each run loads the next file; 'Queue all settings files' runs the whole folder. "
        "Settings missing from the file use KSampler's defaults and are listed on the node."
    )
    EXTENSIONS = SETTINGS_EXTENSIONS
    KIND = "settings"
    DEFAULT_FOLDER = "promptgen"
    RETURN_TYPES = ("STRING", "STRING", "INT", "INT", "FLOAT", SAMPLER_TYPE, SCHEDULER_TYPE, "FLOAT", "INT", "INT",
                    "STRING", "STRING", "STRING", "INT", "INT")
    RETURN_NAMES = (*LOAD_DEFAULTS, "json", "name", "index", "total")
    OUTPUT_TOOLTIPS = (
        "Positive prompt ('' if none was saved).", "Negative prompt ('' if none was saved).",
        "Seed (or noise_seed) of the sampler.", "Steps.", "CFG.", "Sampler name, connects to a KSampler's "
        "sampler_name.", "Scheduler, connects to a KSampler's scheduler.", "Denoise.", "Image width.",
        "Image height.", "Name of the first model loader, e.g. sdxl.safetensors (text).",
        "The whole file as text, for PromptGen Get Setting.", "File name without .json.",
        "Index of the file that was loaded.", "How many .json files are in the folder.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        types = super().INPUT_TYPES()
        types["optional"] = {
            "filename": ("STRING", {"default": "",
                                    "tooltip": "Load this file instead of the one at index, e.g. prompt_0003 or "
                                               "prompt_0003.json, or a full path. Empty = use index."}),
            "sampler_index": ("INT", {"default": 0, "min": 0, "max": 99,
                                      "tooltip": "Which saved KSampler to output when the run had several "
                                                 "(0 = the first)."}),
        }
        return types

    @classmethod
    def fixed_fingerprint(cls, folder="", filename="", **kwargs):
        if str(filename or "").strip():
            try:
                return file_fingerprint(resolve_file(folder, filename, output_dir(), cls.EXTENSIONS))
            except (OSError, ValueError) as e:
                return str(e)
        return super().fixed_fingerprint(folder=folder, **kwargs)

    def load(self, path, sampler_index=0):
        text = read_text_file(path)
        try:
            values, defaulted = loaded_values(parse_settings(text), sampler_index)
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from e
        self._defaulted = defaulted
        return (*values.values(), text)

    def _notes(self) -> list[str]:
        defaulted = getattr(self, "_defaulted", [])
        return [f"Not in the file, used defaults: {', '.join(defaulted)}"] if defaulted else []

    def run(self, folder, index, auto_increment, when_done, unique_id=None, filename="", sampler_index=0):
        if not str(filename or "").strip():
            out = super().run(folder, index, auto_increment, when_done, unique_id, sampler_index=sampler_index)
            out["ui"]["loaded"] += self._notes()
            return out
        # One named file: index and total still describe its place in its folder.
        path = resolve_file(folder, filename, output_dir(), self.EXTENSIONS)
        outputs = self.load(path, sampler_index)
        folder_path, fname = os.path.split(path)
        files = list_files(folder_path, self.EXTENSIONS)
        position = files.index(fname) if fname in files else 0
        return {"ui": {"next_number": [index], "loaded": [path, *self._notes()]},
                "result": (*outputs, os.path.splitext(fname)[0], position, len(files))}


class PromptGenGetSetting:
    DESCRIPTION = (
        "Reads one value from a settings JSON (connect Load Settings' json) by key, e.g. samplers.0.cfg, "
        "resolution.batch_size, loras.0.name or loras.0.strength_model. Numbers pick list items (0 = first, -1 = "
        "last). Outputs it as text, int and float; 'default' is used when the key isn't there."
    )
    CATEGORY = CATEGORY
    RETURN_TYPES = ("STRING", "INT", "FLOAT", "BOOLEAN")
    RETURN_NAMES = ("text", "int", "float", "found")
    OUTPUT_TOOLTIPS = (
        "The value as text (lists and objects as JSON).", "The value as a whole number (0 if it isn't a number).",
        "The value as a number (0.0 if it isn't a number).", "True if the key is in the JSON.",
    )
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "json": ("STRING", {"forceInput": True}),
                "key": ("STRING", {"default": "samplers.0.cfg",
                                   "tooltip": "Dotted path, e.g. resolution.width or loras.0.name."}),
                "default": ("STRING", {"default": "", "tooltip": "Used when the key isn't in the JSON."}),
            },
        }

    def run(self, json, key, default=""):  # noqa: A002 - input names are part of saved workflows
        missing = object()
        value = get_value(parse_settings(json), key, missing)
        found = value is not missing
        if not found:
            value = default
        if isinstance(value, (dict, list)):
            text = settings_json(value)
        elif value is None:
            text = ""
        elif isinstance(value, bool):
            text = str(value).lower()
        else:
            text = str(value)
        as_int, as_float = to_number(value, int), to_number(value, float)
        return {"ui": {"text": [text]},
                "result": (text, as_int or 0, 0.0 if as_float is None else as_float, found)}
