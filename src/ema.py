"""EMA of the model weights, evaluation only (wave 3 rule: every run from now on).

    ema = decay * ema + (1 - decay) * weights,   once per optimizer step

Built on `timm.utils.ModelEmaV3`. Its update walks `state_dict()`, which lists a looped block once per loop slot
(the 2+10 model has 152 entries but only 44 distinct tensors), so the shared block would be updated 10 times per
step and decay 0.999 would act like 0.999^10 = 0.990. `SharedSafeEma` updates every distinct tensor exactly once.
"""
import torch
from timm.utils import ModelEmaV3
from torch import nn


def unique_state_pairs(ema_module: nn.Module, model: nn.Module) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """(ema tensor, model tensor) for every distinct model tensor, in state_dict order, each listed once."""
    pairs, seen = [], set()
    for ema_value, model_value in zip(ema_module.state_dict().values(), model.state_dict().values()):
        if model_value.data_ptr() in seen:
            continue
        seen.add(model_value.data_ptr())
        pairs.append((ema_value, model_value))
    return pairs


class SharedSafeEma(ModelEmaV3):
    """`ModelEmaV3` that updates a weight shared by several slots (looped block) once per step, not once per slot."""

    @torch.no_grad()
    def apply_update_(self, model: nn.Module, decay: float) -> None:
        for ema_value, model_value in unique_state_pairs(self.module, model):
            if ema_value.is_floating_point():
                ema_value.lerp_(model_value.to(ema_value.dtype), 1.0 - decay)
            else:
                ema_value.copy_(model_value)


def make_ema(model: nn.Module, decay: float) -> SharedSafeEma | None:
    """The EMA tracker for `--ema-decay`; decay 0 = off (None, no copy of the model is made)."""
    if not 0.0 <= decay < 1.0:
        raise ValueError(f"--ema-decay must be in [0, 1), got {decay}")
    if decay == 0.0:
        return None
    return SharedSafeEma(model, decay=decay)
