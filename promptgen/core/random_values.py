"""Random numbers that are fully decided by their inputs (seed, min, max, step).

Because the result depends only on the inputs, Save Settings can work out the value a
Random Float node gave in a run from the workflow alone (see core/settings.py).
"""

from __future__ import annotations

import math
import random


def _decimals(step: float) -> int:
    """Decimal places of step (0.25 -> 2), so 0.1 * 3 comes out as 0.3, not 0.30000000000000004."""
    text = f"{step:.10f}".rstrip("0")
    return len(text.split(".")[1]) if "." in text else 0


def random_float(seed: int, minimum: float, maximum: float, step: float = 0.0) -> float:
    """A random float in [minimum, maximum], the same for the same inputs.

    step > 0 picks from minimum, minimum + step, ... up to maximum (every value equally likely).
    step == 0 gives any value in between, rounded to 6 decimals.
    """
    lo, hi = sorted((float(minimum), float(maximum)))
    rng = random.Random(int(seed))
    if step and step > 0:
        count = math.floor((hi - lo) / step + 1e-9)
        value = lo + rng.randint(0, count) * step
        return round(value, max(_decimals(step), _decimals(lo)))
    return round(rng.uniform(lo, hi), 6)
