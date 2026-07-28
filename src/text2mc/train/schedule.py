"""Learning-rate schedules.

Warmup-Stable-Decay (WSD) is the default rather than cosine, for a practical
reason: the stable phase means any checkpoint taken during it is a valid
starting point for a *longer* run, so you can extend training without having
picked the total step count correctly up front.  With cosine, the schedule is
baked into the first step and extending a run means restarting it.  For a
research repository where the right training length is exactly what you are
trying to find out, that matters.
"""

from __future__ import annotations

import math

__all__ = ["lr_at", "make_lr_lambda"]


def lr_at(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int = 1000,
    schedule: str = "wsd",
    decay_frac: float = 0.2,
    min_lr_ratio: float = 0.02,
) -> float:
    """Learning-rate multiplier in ``[0, 1]`` for ``step``."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps

    if schedule == "constant":
        return 1.0

    if schedule == "cosine":
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    if schedule == "wsd":
        decay_steps = max(1, int(total_steps * decay_frac))
        decay_start = total_steps - decay_steps
        if step < decay_start:
            return 1.0
        progress = (step - decay_start) / decay_steps
        progress = min(1.0, max(0.0, progress))
        # 1 - sqrt decay: empirically a better tail than linear for WSD.
        return max(min_lr_ratio, 1.0 - math.sqrt(progress) * (1 - min_lr_ratio))

    raise ValueError(f"unknown schedule {schedule!r}; use wsd, cosine or constant")


def make_lr_lambda(**kwargs):
    """Adapter for ``torch.optim.lr_scheduler.LambdaLR``."""
    return lambda step: lr_at(step, **kwargs)
