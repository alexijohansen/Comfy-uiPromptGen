"""Random Float: a random number between min and max, e.g. for a KSampler's cfg."""

from __future__ import annotations

from ..comfy import CATEGORY
from ..core.random_values import random_float

SEED_MAX = 0xFFFFFFFFFFFFFFFF


class PromptGenRandomFloat:
    DESCRIPTION = (
        "Outputs a random number between min and max, for example for a KSampler's cfg. With step 0.5 you only "
        "get 4.0, 4.5, 5.0 ...; with step 0 any value. The number comes from the seed: set the seed to randomize "
        "for a new number every run, or fixed to repeat one. Save Settings records the number that was used."
    )
    CATEGORY = CATEGORY
    RETURN_TYPES = ("FLOAT", "STRING")
    RETURN_NAMES = ("value", "text")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "min": ("FLOAT", {"default": 4.0, "min": -10000.0, "max": 10000.0, "step": 0.01}),
                "max": ("FLOAT", {"default": 8.0, "min": -10000.0, "max": 10000.0, "step": 0.01}),
                "step": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 10000.0, "step": 0.01,
                                   "tooltip": "Round to multiples of this, counted from min. 0 = no rounding."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": SEED_MAX, "control_after_generate": True,
                                 "tooltip": "Same seed, same number. Set to randomize for a new number every run."}),
            },
        }

    def run(self, min, max, step, seed):  # noqa: A002 - input names are part of saved workflows
        value = random_float(seed, min, max, step)
        return {"ui": {"text": [str(value)]}, "result": (value, str(value))}
