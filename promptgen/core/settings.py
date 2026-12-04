"""Collecting the generation settings of a ComfyUI API prompt (samplers, models, LoRAs, resolution)."""

from __future__ import annotations

import json
from typing import Any

from .random_values import random_float

SAMPLER_KEYS = ["seed", "noise_seed", "steps", "cfg", "sampler_name", "scheduler", "denoise",
                "add_noise", "start_at_step", "end_at_step", "return_with_leftover_noise"]
# Any node with one of these inputs counts as a model loader
# (Load Checkpoint, Load Diffusion Model / UNETLoader, GGUF loaders, ...).
MODEL_NAME_INPUTS = ("ckpt_name", "unet_name", "model_name")
LORA_STRENGTH_INPUTS = ("strength_model", "strength_clip", "strength")
VALUE_INPUTS = ("value", "seed", "noise_seed", "int", "float", "number")
MAX_LINK_DEPTH = 5


def _random_float_value(prompt: dict, inputs: dict, depth: int) -> Any:
    args = [resolve_value(prompt, inputs.get(k), depth + 1) for k in ("seed", "min", "max", "step")]
    if any(isinstance(a, str) or a is None for a in args):  # an input we couldn't follow
        return None
    return random_float(*args)


# Nodes whose output is worked out from their inputs instead of read from one of them.
# Random Float's number depends only on seed, min, max and step, so it can be recomputed here.
COMPUTED_NODES = {"PromptGenRandomFloat": _random_float_value}


def _is_link(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)


def resolve_value(prompt: dict, value: Any, depth: int = 0) -> Any:
    """Follow a link [node_id, slot] back to a plain value. Best effort.

    Works for primitive/seed-style nodes (an input named value, seed, int, ... or a single input)
    and for nodes in COMPUTED_NODES (Random Float).
    Anything else is shown as '(from <type> node <id>)'.
    """
    if not _is_link(value):
        return value
    node = prompt.get(value[0], {})
    inputs = node.get("inputs", {})
    label = f"(from {node.get('class_type', '?')} node {value[0]})"
    if depth >= MAX_LINK_DEPTH:
        return label
    compute = COMPUTED_NODES.get(node.get("class_type"))
    if compute is not None:
        computed = compute(prompt, inputs, depth)
        return label if computed is None else computed
    for key in VALUE_INPUTS:
        if key in inputs:
            return resolve_value(prompt, inputs[key], depth + 1)
    if len(inputs) == 1:
        return resolve_value(prompt, next(iter(inputs.values())), depth + 1)
    return label


def _is_sampler(class_type: str, inputs: dict) -> bool:
    return class_type.startswith("KSampler") or ("sampler_name" in inputs and "steps" in inputs)


def _sorted_nodes(prompt: dict):
    return sorted(prompt.items(), key=lambda kv: (len(kv[0]), kv[0]))


def _model_entry(prompt: dict, nid: str, ctype: str, inputs: dict) -> dict | None:
    for key in MODEL_NAME_INPUTS:
        if key in inputs and "lora_name" not in inputs:
            return {"node": nid, "type": ctype, "name": resolve_value(prompt, inputs[key])}
    return None


def _lora_entries(prompt: dict, nid: str, ctype: str, inputs: dict) -> list[dict]:
    """LoRAs in one node: LoraLoader / LoraLoaderModelOnly style (lora_name + strengths),
    or multi-LoRA nodes that store each LoRA as a dict like {"on": true, "lora": ..., "strength": ...}."""
    loras = []
    if "lora_name" in inputs:
        entry = {"node": nid, "type": ctype, "name": resolve_value(prompt, inputs["lora_name"])}
        entry.update({k: resolve_value(prompt, inputs[k]) for k in LORA_STRENGTH_INPUTS if k in inputs})
        loras.append(entry)
    for value in inputs.values():
        if isinstance(value, dict) and value.get("lora") and value.get("on", True):
            entry = {"node": nid, "type": ctype, "name": value["lora"]}
            entry.update({k: value[k] for k in ("strength", "strengthTwo") if k in value})
            loras.append(entry)
    return loras


def collect_settings(prompt: dict | None, image_shape: tuple | None = None,
                     positive: str | None = None, negative: str | None = None) -> dict:
    """Settings of a run as a dict, ready to be written as JSON.

    image_shape is (batch, height, width, channels) of the decoded image, if available;
    otherwise the size is taken from the Empty Latent Image node.
    """
    prompt = prompt or {}
    samplers, models, loras = [], [], []
    for nid, node in _sorted_nodes(prompt):
        ctype, inputs = node.get("class_type", ""), node.get("inputs", {})
        if _is_sampler(ctype, inputs):
            entry = {"node": nid, "type": ctype}
            entry.update({k: resolve_value(prompt, inputs[k]) for k in SAMPLER_KEYS if k in inputs})
            samplers.append(entry)
            continue
        model = _model_entry(prompt, nid, ctype, inputs)
        if model:
            models.append(model)
        loras += _lora_entries(prompt, nid, ctype, inputs)

    resolution = None
    if image_shape is not None:
        resolution = {"width": image_shape[2], "height": image_shape[1], "batch_size": image_shape[0],
                      "source": "image"}
    else:
        for nid, node in _sorted_nodes(prompt):
            inputs = node.get("inputs", {})
            if "width" in inputs and "height" in inputs and "Latent" in node.get("class_type", ""):
                resolution = {
                    "width": resolve_value(prompt, inputs["width"]),
                    "height": resolve_value(prompt, inputs["height"]),
                    "batch_size": resolve_value(prompt, inputs.get("batch_size", 1)),
                    "source": f"{node['class_type']} node {nid}",
                }
                break

    return {
        "positive_prompt": positive,
        "negative_prompt": negative,
        "model": models[0]["name"] if models else None,
        "models": models,
        "loras": loras,
        "resolution": resolution,
        "samplers": samplers,
    }


def settings_json(settings: dict) -> str:
    return json.dumps(settings, indent=2, ensure_ascii=False)


# ---- loading a saved settings file back ------------------------------------------------------

SETTINGS_EXTENSIONS = (".json",)

# What Load Settings outputs, with the value used when the file doesn't have it.
# Same defaults as ComfyUI's KSampler and Empty Latent Image (except the size).
LOAD_DEFAULTS = {
    "positive_prompt": "",
    "negative_prompt": "",
    "seed": 0,
    "steps": 20,
    "cfg": 8.0,
    "sampler_name": "euler",
    "scheduler": "normal",
    "denoise": 1.0,
    "width": 1024,
    "height": 1024,
    "model": "",
}
# Not worth a warning when missing: an empty negative prompt is normal.
_QUIET_WHEN_MISSING = {"positive_prompt", "negative_prompt", "model"}


def parse_settings(text: str) -> dict:
    """The dict in a settings .json file. ValueError if it isn't one."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Not valid JSON: {e}") from e
    if not isinstance(data, dict):
        raise ValueError("Not a settings file: the JSON is not an object ({...}).")
    return data


def get_value(data: Any, key: str, default: Any = None) -> Any:
    """Value at a dotted key such as 'samplers.0.cfg' or 'resolution.width'; default if any part is missing.

    Numbers pick list items (0 is the first, -1 the last). An empty key gives data itself.
    """
    key = str(key).strip()
    if not key:
        return data
    value = data
    for part in key.split("."):
        part = part.strip()
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and part.lstrip("-").isdigit() and -len(value) <= int(part) < len(value):
            value = value[int(part)]
        else:
            return default
    return value


def to_number(value: Any, kind: type) -> int | float | None:
    """value as int or float, or None if it isn't a number (e.g. '(from X node 3)' or null).

    Numeric text like '6.5' counts. True/False give 1/0. An int from a float is rounded.
    """
    if isinstance(value, bool):
        value = int(value)
    elif isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            return None
    if not isinstance(value, (int, float)) or value != value or value in (float("inf"), float("-inf")):
        return None
    return int(round(value)) if kind is int else float(value)


def _convert(value: Any, default: Any) -> Any:
    if isinstance(default, str):
        return value if isinstance(value, str) and not value.startswith("(from ") else None
    return to_number(value, type(default))


def loaded_values(data: dict, sampler_index: int = 0) -> tuple[dict, list[str]]:
    """(values for every key of LOAD_DEFAULTS, names of the settings that used the default).

    The sampler settings come from samplers[sampler_index] (0 = the first KSampler of the saved run).
    """
    samplers = data.get("samplers") or []
    if samplers and not 0 <= sampler_index < len(samplers):
        raise ValueError(f"sampler_index {sampler_index}, but the file has {len(samplers)} sampler(s) "
                         f"(0-{len(samplers) - 1}).")
    sampler = samplers[sampler_index] if samplers else {}
    resolution = data.get("resolution") or {}
    raw = {
        "positive_prompt": data.get("positive_prompt"),
        "negative_prompt": data.get("negative_prompt"),
        "model": data.get("model"),
        "seed": sampler.get("seed", sampler.get("noise_seed")),
        "width": resolution.get("width"),
        "height": resolution.get("height"),
        **{k: sampler.get(k) for k in ("steps", "cfg", "sampler_name", "scheduler", "denoise")},
    }
    values, defaulted = {}, []
    for key, default in LOAD_DEFAULTS.items():
        value = _convert(raw[key], default)
        if value is None:
            value = default
            if key not in _QUIET_WHEN_MISSING:
                defaulted.append(key)
        values[key] = value
    if values["seed"] < 0:
        values["seed"], defaulted = 0, defaulted + ["seed"]
    return values, defaulted
