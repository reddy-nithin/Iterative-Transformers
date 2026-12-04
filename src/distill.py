"""Distillation from the fine-tuned 12-block ViT-Tiny into the looped 2+10 model (T33 v2): seven ways of copying.

Teacher: a frozen checkpoint (T37, 85.08), eval mode, no gradient, same augmented batch as the student.
Path ladder: student state after loop k (k = 1..10) <-> teacher output of 1-based layer k + 2 (0-based block k + 1).
Path loss per loop, on parameter-free layernorm of both sides (float32):
    L_k = w_cls * MSE(CLS) + MSE(patch tokens)          (decided 2026-12-04: two terms, w_cls = 2)
Teacher forcing (TF) term at loop k: the student's looped block applied to the teacher's layer k + 1 output, compared
with the teacher's layer k + 2 output. Path copy = lambda * TF + (1 - lambda) * self-fed, both averaged over loops.
The CE forward pass is always self-fed.

Modes (one per arm):          copying loss                          fade (over optimizer steps)
    final_cls          a      1 - cos(final CLS after each own final norm)   none
    final_logits       b      tau^2 KL(teacher soft || student soft), tau 4  none
    path_tf_quarter    c      path copy                              TF lambda 0.5 -> 0 over the first 25%
    path_tf_half       d      path copy                              TF lambda 0.5 -> 0 over the first 50%
    path_off_quarter   e      self-fed path copy only                path weight 1 -> 0 by 25%, then CE only
    path_off_half      f      self-fed path copy only                path weight 1 -> 0 by 50%
    path_full_readout  g      as c, CE = mean over loops t = 1..10 of CE_t (EQUAL weights, not T13's 0.85^(10-t))
loss = CE + distill_weight * copy, where copy = path_beta * path_weight * path copy for the path modes.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from src.models import build
from src.per_loop_readout import embed, readout, split_loop

DISTILL_MODES = ("none", "final_cls", "final_logits", "path_tf_quarter", "path_tf_half", "path_off_quarter",
                 "path_off_half", "path_full_readout")
TF_START = 0.5  # Raptor: teacher-forcing mix starts at 0.5
TEACHER_EXPECTED_ACC = 85.08  # T37-a final test top-1
TEACHER_ACC_TOLERANCE = 0.05


@dataclass(frozen=True)
class Schedule:
    """How a mode fades: TF mix fade length and path-weight fade length, as fractions of all training steps."""
    tf_fraction: float = 0.0     # > 0: TF lambda fades 0.5 -> 0 over this fraction; 0 = no TF term
    off_fraction: float = 0.0    # > 0: path weight fades 1 -> 0 by this fraction; 0 = path weight stays 1
    every_loop_ce: bool = False  # T33-g: CE averaged over all loops with equal weights


SCHEDULES = {
    "path_tf_quarter": Schedule(tf_fraction=0.25),
    "path_tf_half": Schedule(tf_fraction=0.5),
    "path_off_quarter": Schedule(off_fraction=0.25),
    "path_off_half": Schedule(off_fraction=0.5),
    "path_full_readout": Schedule(tf_fraction=0.25, every_loop_ce=True),
}


def linear_fade(start: float, step: int, total_steps: int, fraction: float) -> float:
    """start at step 0, falling linearly to 0 at step fraction * total_steps, 0 afterwards."""
    end = fraction * total_steps
    if end <= 0:
        return 0.0
    return start * max(0.0, 1.0 - step / end)


def tf_lambda(mode: str, step: int, total_steps: int) -> float:
    """Teacher-forcing mix lambda at optimizer step `step` (0 for modes without TF)."""
    schedule = SCHEDULES.get(mode)
    if schedule is None or schedule.tf_fraction == 0:
        return 0.0
    return linear_fade(TF_START, step, total_steps, schedule.tf_fraction)


def path_weight(mode: str, step: int, total_steps: int) -> float:
    """Weight of the path copy at `step`: fades for path_off_*, 1 for the other path modes, 0 for the final modes."""
    schedule = SCHEDULES.get(mode)
    if schedule is None:
        return 0.0
    if schedule.off_fraction == 0:
        return 1.0
    return linear_fade(1.0, step, total_steps, schedule.off_fraction)


def load_teacher(path: str, device: torch.device) -> nn.Module:
    """The frozen teacher, rebuilt from the model name and kwargs stored in its checkpoint (strict load)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    teacher = build(checkpoint["model"], pretrained=False, **checkpoint["model_kwargs"])
    teacher.load_state_dict(checkpoint["state_dict"], strict=True)
    teacher.eval().requires_grad_(False)
    return teacher.to(device)


@torch.no_grad()
def teacher_layer_states(teacher: nn.Module, x: torch.Tensor) -> list[torch.Tensor]:
    """Outputs of every teacher block, index i = 0-based block i (1-based layer i + 1)."""
    state, states = embed(teacher, x), []
    for block in teacher.blocks:
        state = block(state)
        states.append(state)
    return states


def token_norm(state: torch.Tensor) -> torch.Tensor:
    """Parameter-free layernorm over channels, in float32."""
    return F.layer_norm(state.float(), (state.shape[-1],))


def path_term(student: torch.Tensor, teacher: torch.Tensor, cls_weight: float) -> torch.Tensor:
    """w_cls * MSE(CLS) + MSE(patch tokens) after parameter-free layernorm on both sides."""
    s, t = token_norm(student), token_norm(teacher)
    return cls_weight * F.mse_loss(s[:, 0], t[:, 0]) + F.mse_loss(s[:, 1:], t[:, 1:])


def student_loop_states(model: nn.Module, x: torch.Tensor) -> tuple[list[torch.Tensor], int]:
    """(states after every body loop k = 1..L, number of head blocks). No tail allowed (2+r layout)."""
    head, body, tail, n_loops = split_loop(model)
    if tail:
        raise ValueError("distillation needs the h+r layout without tail blocks")
    if hasattr(body, "reset"):
        body.reset()
    state = embed(model, x)
    for block in head:
        state = block(state)
    states = []
    for _ in range(n_loops):
        state = body(state)
        states.append(state)
    return states, len(head)


class Distiller:
    """One copying method (`mode`) with its frozen teacher; `step()` computes one training batch's loss."""

    def __init__(self, mode: str, teacher: nn.Module, weight: float = 1.0, tau: float = 4.0,
                 cls_weight: float = 2.0, beta: float = 1.0):
        if mode not in DISTILL_MODES[1:]:
            raise ValueError(f"unknown distill mode {mode!r}; choose from {list(DISTILL_MODES[1:])}")
        self.mode, self.teacher = mode, teacher
        self.weight, self.tau, self.cls_weight, self.beta = weight, tau, cls_weight, beta
        self.last_tf_lambda = 0.0
        self.last_path_weight = 0.0

    def path_copy(self, model: nn.Module, states: list[torch.Tensor], head_count: int,
                  teacher_states: list[torch.Tensor], lam: float) -> torch.Tensor:
        """lambda * TF + (1 - lambda) * self-fed, each averaged over loops (TF skipped when lambda = 0)."""
        if head_count + len(states) != len(teacher_states):
            raise ValueError(f"path ladder needs head + loops = teacher depth, got {head_count} + {len(states)} "
                             f"vs {len(teacher_states)}")
        targets = teacher_states[head_count:]  # loop k (1-based) <-> 0-based teacher block head_count + k - 1
        self_fed = torch.stack([path_term(s, t, self.cls_weight) for s, t in zip(states, targets)]).mean()
        if lam == 0.0:
            return self_fed
        _, body, _, _ = split_loop(model)
        inputs = teacher_states[head_count - 1: -1]  # the teacher state one layer before each target
        forced = torch.stack([path_term(body(inp), t, self.cls_weight) for inp, t in zip(inputs, targets)]).mean()
        return lam * forced + (1 - lam) * self_fed

    def step(self, model: nn.Module, x: torch.Tensor, y: torch.Tensor, criterion: nn.Module, step: int,
             total_steps: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """(final logits, loss, CE used in the loss, stats {train_ce, train_distill_loss}) for one batch."""
        states, head_count = student_loop_states(model, x)
        _, _, tail, _ = split_loop(model)
        final_state = states[-1]
        logits = readout(model, final_state, tail)
        schedule = SCHEDULES.get(self.mode, Schedule())
        if schedule.every_loop_ce:
            ce = torch.stack([criterion(readout(model, s, tail), y) for s in states]).mean()
        else:
            ce = criterion(logits, y)
        stats = {"train_ce": ce.detach()}
        lam, pw = tf_lambda(self.mode, step, total_steps), path_weight(self.mode, step, total_steps)
        self.last_tf_lambda, self.last_path_weight = lam, pw
        if self.mode.startswith("path") and pw == 0.0:
            return logits, ce, ce, stats  # path copy switched off (e, f after the fade): CE only, no teacher pass
        teacher_states = teacher_layer_states(self.teacher, x)
        if self.mode == "final_cls":
            student_cls = model.norm(final_state)[:, 0].float()
            teacher_cls = self.teacher.norm(teacher_states[-1])[:, 0].float()
            copy = (1 - F.cosine_similarity(student_cls, teacher_cls, dim=-1)).mean()
            weighted = copy
        elif self.mode == "final_logits":
            with torch.no_grad():
                teacher_logits = self.teacher.forward_head(self.teacher.norm(teacher_states[-1]))
            copy = self.tau ** 2 * F.kl_div(F.log_softmax(logits.float() / self.tau, dim=-1),
                                            F.softmax(teacher_logits.float() / self.tau, dim=-1),
                                            reduction="batchmean")
            weighted = copy
        else:
            copy = self.path_copy(model, states, head_count, teacher_states, lam)
            weighted = self.beta * pw * copy
        stats["train_distill_loss"] = copy.detach()
        return logits, ce + self.weight * weighted, ce, stats
