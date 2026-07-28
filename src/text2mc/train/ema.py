"""Exponential moving average of model weights.

Diffusion models are evaluated from an EMA copy, not the live weights -- the
gap is large enough that comparing a non-EMA sample against a published number
is meaningless.  Decay 0.9999 is the standard choice and is what the MDLM
reference uses.

The warmup rule ``min(decay, (1 + step) / (10 + step))`` matters more than it
looks: at step 100 a fixed 0.9999 average is still ~99% initialisation noise, so
early checkpoints would be useless for the sample-based eval that runs during
training.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator

import torch
from torch import nn

__all__ = ["ModelEMA"]


class ModelEMA:
    """Keeps a shadow copy of a model's parameters and buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.9999, *, warmup: bool = True) -> None:
        self.decay = decay
        self.warmup = warmup
        self.step = 0
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    def _decay_at(self, step: int) -> float:
        if not self.warmup:
            return self.decay
        return min(self.decay, (1 + step) / (10 + step))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step += 1
        d = self._decay_at(self.step)
        msd = model.state_dict()
        for k, v in self.shadow.state_dict().items():
            src = msd[k]
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src.detach(), alpha=1.0 - d)
            else:
                v.copy_(src)  # integer buffers (vocab lookup tables) are copied

    def state_dict(self) -> dict:
        return {"decay": self.decay, "step": self.step, "shadow": self.shadow.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        self.decay = state.get("decay", self.decay)
        self.step = state.get("step", 0)
        self.shadow.load_state_dict(state["shadow"])

    def to(self, *args, **kwargs) -> ModelEMA:
        self.shadow.to(*args, **kwargs)
        return self

    def parameters(self) -> Iterator[torch.nn.Parameter]:  # pragma: no cover
        return self.shadow.parameters()

    @property
    def module(self) -> nn.Module:
        return self.shadow
