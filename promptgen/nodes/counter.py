"""Counter: a number that moves on by one every run."""

from __future__ import annotations

import json

from ..comfy import CATEGORY
from ..core.counting import reset_counter, take_number
from ..core.filenames import clean_name
from .common import INT_MAX, AutoIncrementNode, auto_increment_input


def _job_number(job: str) -> int | None:
    """The number the 'Queue range' button stamped on this run, or None for a plain Run."""
    if not str(job or "").strip():
        return None
    try:
        number = int(json.loads(job)["number"])
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f"Bad job from the Queue range button: {job!r}") from e
    if number < 0:
        raise ValueError(f"The Queue range button sent a negative number: {number}")
    return number


class PromptGenCounter(AutoIncrementNode):
    DESCRIPTION = (
        "Outputs current_number and 'prefix_0001'. With auto_increment on, the number goes up by 1 every run, "
        "also in a batch. Type a number to jump to it. The 'Queue range' button queues one run for every number "
        "from queue_from to queue_to. Nothing is stored on disk."
    )
    CATEGORY = CATEGORY
    RETURN_TYPES = ("INT", "STRING")
    RETURN_NAMES = ("number", "name")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prefix": ("STRING", {"default": "prompt"}),
                "digits": ("INT", {"default": 4, "min": 1, "max": 12}),
                # wider than INT_MAX on purpose: kept as it was for saved workflows
                "current_number": ("INT", {"default": 1, "min": 0, "max": 0x7FFFFFFFFFFFFFFF}),
                "auto_increment": auto_increment_input(),
                "queue_from": ("INT", {"default": 1, "min": 0, "max": INT_MAX,
                                       "tooltip": "First number the 'Queue range' button queues."}),
                "queue_to": ("INT", {"default": 10, "min": 0, "max": INT_MAX,
                                     "tooltip": "Last number the 'Queue range' button queues (included)."}),
            },
            "optional": {
                # Filled in by the 'Queue range' button for each queued run (hidden on the node): {"number": n}.
                # Empty for a plain Run, which counts as usual.
                "job": ("STRING", {"default": ""}),
            },
            "hidden": cls.HIDDEN,
        }

    def run(self, prefix, digits, current_number, auto_increment, queue_from=1, queue_to=10, job="",
            unique_id=None):
        # queue_from / queue_to are only read by the 'Queue range' button in the browser.
        key = ("counter", unique_id)
        n = _job_number(job)
        if n is None:
            n = take_number(key, current_number, auto_increment)
            ui = {"next_number": [n + 1 if auto_increment else n]}
        else:
            # A range run uses exactly its stamped number. The count is forgotten, so a plain Run afterwards
            # starts from the field, which the button set to the number after the range.
            reset_counter(key)
            ui = {"next_number": [n + 1]} if auto_increment else {}
        padded = str(n).zfill(digits)
        name = clean_name(f"{prefix}_{padded}" if prefix else padded)
        return {"ui": ui, "result": (n, name)}
