"""Fine-tune baseline or iterative ViT-Tiny on CIFAR-100. Same recipe for both.

Example:  python -m src.train --model baseline --epochs 10
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.data import make_loaders
from src.metrics import count_gflops, count_params, measure_throughput
from src.mlflow_log import start_tracking
from src.models import NUM_CLASSES, build
from src.center_loss import center_loss, ema_update, loop_features
from src.cls_gate import CLS_GATES
from src.cls_update_loss import CLS_UPDATE_LOSSES, cls_update_penalty
from src.distill import DISTILL_MODES
from src.per_loop_readout import READOUT_LOSSES, per_loop_logits, per_loop_logits_and_cls, readout_loss
from src.random_loops import forward_loops, sample_loops

CENTER_WARMUP_EPOCHS = 1  # T30: alpha = 0 during the first epoch while the prototypes warm up


def build_parser() -> argparse.ArgumentParser:
    """The src.train flag parser (every flag, default and help text in one place; src.train_h reuses it)."""
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["baseline", "scratch", "iterative", "lora", "unroll", "hbt"], required=True)
    p.add_argument("--block-idx", type=int, default=0, help="which pretrained block to reuse (init=block)")
    p.add_argument("--init", choices=["block", "avg"], default=None,
                   help="shared block: one pretrained block or the mean of all 12 "
                        "(default: block for iterative, avg for lora)")
    p.add_argument("--rank", type=int, default=2, help="LoRA rank per iteration (lora)")
    p.add_argument("--lora-init", choices=["svd", "zero"], default="svd", help="LoRA start (lora)")
    p.add_argument("--unique-blocks", type=int, default=1,
                   help="unroll: number of distinct blocks n (blocks 0..n-2 kept, block n-1 repeated)")
    p.add_argument("--head-blocks", type=int, default=1, help="hbt: free blocks before the repeated body")
    p.add_argument("--tail-blocks", type=int, default=1, help="hbt: free blocks after the repeated body")
    p.add_argument("--inject", action="store_true", help="hbt: add the head output to the body input every loop")
    p.add_argument("--hbt-pretrained", action="store_true",
                   help="hbt: head/body/tail are copies of pretrained blocks --head-idx/--body-idx/--tail-idx (T11)")
    p.add_argument("--head-idx", type=int, default=0, help="hbt --hbt-pretrained: pretrained block for the head")
    p.add_argument("--body-idx", type=int, default=0, help="hbt --hbt-pretrained: pretrained block for the body")
    p.add_argument("--tail-idx", type=int, default=11, help="hbt --hbt-pretrained: pretrained block for the tail")
    p.add_argument("--coverage-mask", action="store_true",
                   help="unroll: coverage mask on the repeated block's CLS attention (T14; src.coverage_mask)")
    p.add_argument("--coverage-mask-v2-eta", type=float, default=None,
                   help="unroll: coverage mask v2 with this FIXED eta (T16; drains only above-fair-share reads)")
    p.add_argument("--zero-mean-value", action="store_true",
                   help="unroll: the repeated block's CLS row reads zero-mean patch values (T20; src.zero_mean_value)")
    p.add_argument("--cls-only-loop", action="store_true",
                   help="unroll: the repeated block updates only CLS; patches stay the head output (T28; src.cls_only_loop)")
    p.add_argument("--concat-inject", action="store_true",
                   help="unroll: concat + linear adapter injection of the head output before every loop (T29; "
                        "src.concat_inject). Not the hbt --inject (T9, plain addition)")
    p.add_argument("--center-loss-weight", type=float, default=0.0,
                   help="with --readout-loss every_loop: add alpha * per-loop center loss to EMA class prototypes "
                        "(T30; src.center_loss); alpha = 0 during epoch 1. 0 = off")
    p.add_argument("--random-loops", action="store_true",
                   help="unroll, final-only loss: sample the number of body loops per training batch (T31; "
                        "src.random_loops). Evaluation keeps the fixed loop count")
    p.add_argument("--body-loops", type=int, default=None,
                   help="unroll: apply the repeated block N times, in training and at test (T36); "
                        "default: 12 - unique_blocks + 1, as before")
    p.add_argument("--body-init-range", type=int, nargs=2, metavar=("START", "END"), default=None,
                   help="unroll: start the repeated block as the element-wise mean of pretrained blocks START..END "
                        "(inclusive, 0-based) (T38); default: pretrained block unique_blocks - 1, as before")
    p.add_argument("--cls-update-loss", choices=CLS_UPDATE_LOSSES, default="none",
                   help="looped models with --readout-loss: add the T17 term on successive CLS updates (orth = "
                        "near-orthogonal, orth_large = + size floor; src.cls_update_loss); none = as before")
    p.add_argument("--readout-loss", choices=READOUT_LOSSES, default="none",
                   help="looped models: train on a readout after every body loop (T13; src.per_loop_readout); "
                        "none = only the final output, as before")
    p.add_argument("--ema-decay", type=float, default=0.0,
                   help="EMA of the weights at this decay, evaluation only (src.ema); 0 = off, default = as before")
    p.add_argument("--cls-gate", choices=CLS_GATES, default="none",
                   help="unroll: learned gate on the looped block's CLS update (T43; src.cls_gate); "
                        "none = default = as before")
    p.add_argument("--cls-gate-bias", type=float, default=3.0,
                   help="with --cls-gate: starting gate bias b (alpha = sigmoid(b) about 0.95); default = as before")
    p.add_argument("--kl-settle-weight", type=float, default=0.0,
                   help="unroll, final-only loss: add weight * mean_t KL(stopgrad(p_t) || p_(t-1)) (T42; "
                        "src.kl_settle); 0 = off, default = as before")
    p.add_argument("--loop-scales", action="store_true",
                   help="unroll: per-loop scales s_attn, s_mlp, s_out from the loop number (T45-a; src.loop_extras); "
                        "off = default = as before")
    p.add_argument("--registers", type=int, default=0,
                   help="unroll: this many learned register tokens (T45-b; src.loop_extras); 0 = default = as before")
    p.add_argument("--distill", choices=DISTILL_MODES, default="none",
                   help="unroll: copy a frozen teacher (T33; src.distill); none = default = as before")
    p.add_argument("--teacher-checkpoint", default=None,
                   help="with --distill: the teacher checkpoint (required then); default = as before")
    p.add_argument("--distill-weight", type=float, default=1.0,
                   help="with --distill: weight of the copying loss; default = as before")
    p.add_argument("--distill-tau", type=float, default=4.0,
                   help="with --distill final_logits: temperature tau; default = as before")
    p.add_argument("--path-cls-weight", type=float, default=2.0,
                   help="with --distill path_*: CLS weight w_cls in the path loss; default = as before")
    p.add_argument("--path-beta", type=float, default=1.0,
                   help="with --distill path_*: path loss weight beta; default = as before")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--head-lr", type=float, default=None, help="separate lr for the classifier head (default: --lr)")
    p.add_argument("--lora-lr", type=float, default=None,
                   help="lora: separate lr for the per-loop LoRA factors (default: --lr)")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--subset", type=int, default=0, help="use N train/val images (smoke test)")
    p.add_argument("--data-root", default="data")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--tag", default="", help="suffix for output filenames")
    p.add_argument("--save-checkpoint", default=None,
                   help="write model weights here after every epoch (keep it out of the repo)")
    p.add_argument("--mlflow", action="store_true",
                   help="log this run to MLflow (needs MLFLOW_TRACKING_URI and --mlflow-tags); off = as before")
    p.add_argument("--mlflow-tags", default=None,
                   help='with --mlflow: "task=T42,wave=4,purpose=hypothesis[,key=value...]" (task, wave, purpose required)')
    p.add_argument("--mlflow-experiment", default="itertf-tasks", help="with --mlflow: MLflow experiment name")
    p.add_argument("--mlflow-run-name", default=None,
                   help="with --mlflow: name shown in the dashboard, e.g. T43-a-s0 (default: model plus --tag)")
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse src.train flags. argv=None reads sys.argv, as before."""
    return build_parser().parse_args(argv)


def model_kwargs(args) -> dict:
    if args.model == "iterative":
        return {"block_idx": args.block_idx, "init": args.init or "block"}
    if args.model == "lora":
        return {"block_idx": args.block_idx, "init": args.init or "avg",
                "rank": args.rank, "lora_init": args.lora_init}
    if args.model == "unroll":
        kwargs = {"unique_blocks": args.unique_blocks}
        if getattr(args, "coverage_mask", False):  # added only when on, so older unroll checkpoints rebuild unchanged
            kwargs["coverage_mask"] = True
        if getattr(args, "coverage_mask_v2_eta", None) is not None:  # same: only when on
            kwargs["coverage_mask_v2_eta"] = args.coverage_mask_v2_eta
        if getattr(args, "zero_mean_value", False):  # same: only when on
            kwargs["zero_mean_value"] = True
        if getattr(args, "cls_only_loop", False):  # same: only when on
            kwargs["cls_only_loop"] = True
        if getattr(args, "concat_inject", False):  # same: only when on
            kwargs["concat_inject"] = True
        if getattr(args, "body_loops", None) is not None:  # same: only when set
            kwargs["body_loops"] = args.body_loops
        if getattr(args, "body_init_range", None) is not None:  # same: only when set
            kwargs["body_init_range"] = tuple(args.body_init_range)
        if getattr(args, "cls_gate", "none") != "none":  # same: only when on (T43)
            kwargs.update(cls_gate=args.cls_gate, cls_gate_bias=args.cls_gate_bias)
        if getattr(args, "loop_scales", False):  # same: only when on (T45-a)
            kwargs["loop_scales"] = True
        if getattr(args, "registers", 0):  # same: only when on (T45-b)
            kwargs["registers"] = args.registers
        return kwargs
    if args.model == "hbt":
        kwargs = {"head_blocks": args.head_blocks, "tail_blocks": args.tail_blocks, "inject": args.inject}
        # added only when on, so T9 checkpoints (saved without these keys) and older callers stay as they were
        if getattr(args, "hbt_pretrained", False):
            kwargs.update(pretrained_init=True, head_idx=args.head_idx, body_idx=args.body_idx, tail_idx=args.tail_idx)
        return kwargs
    return {}


def save_checkpoint(path: str, model: nn.Module, model_name: str, kwargs: dict, epoch: int, test_acc: float,
                    extra: dict | None = None, *, score_key: str = "test_acc") -> None:
    """Weights plus what is needed to rebuild the model (`src.models.build(model_name, **kwargs)`). `extra` adds
    keys that are not part of the model (T30: the EMA class prototypes). `score_key` names the accuracy entry
    ("val_acc" when training is scored on a validation split; default unchanged)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model_name, "model_kwargs": kwargs, "state_dict": model.state_dict(),
                "epoch": epoch, score_key: test_acc, **(extra or {})}, path)


def check_options(args) -> None:
    """Reject flag combinations the T28-T31 options do not support (each is one change to its reference)."""
    unroll_only = {"--cls-only-loop": args.cls_only_loop, "--concat-inject": args.concat_inject,
                   "--random-loops": args.random_loops}
    for flag, on in unroll_only.items():
        if on and args.model != "unroll":
            raise ValueError(f"{flag} works with --model unroll only")
    body_loops = getattr(args, "body_loops", None)  # older callers build args without it
    if body_loops is not None:
        if args.model != "unroll":
            raise ValueError("--body-loops works with --model unroll only")
        if body_loops < 1:
            raise ValueError("--body-loops must be >= 1")
        if body_loops == 1 and (args.readout_loss != "none" or args.random_loops):
            raise ValueError("--body-loops 1 has no repeated block, so per-loop readouts and --random-loops cannot "
                             "find the loop (src.per_loop_readout.split_loop)")
    if getattr(args, "body_init_range", None) is not None and args.model != "unroll":
        raise ValueError("--body-init-range works with --model unroll only")
    if args.center_loss_weight < 0:
        raise ValueError("--center-loss-weight must be >= 0")
    if args.center_loss_weight > 0 and (args.readout_loss != "every_loop" or args.cls_update_loss != "none"):
        raise ValueError("--center-loss-weight needs --readout-loss every_loop and no --cls-update-loss (T30)")
    if args.random_loops and args.readout_loss != "none":
        raise ValueError("--random-loops uses the final-only loss (T31); drop --readout-loss")
    check_wave4_options(args)

def check_wave4_options(args) -> None:
    """Reject combinations the wave-4 options (EMA, T43 gate, T42 KL settle, T45 scales/registers, T33 distill) do
    not support. Older callers build args without these dests: missing = off."""
    ema_decay = getattr(args, "ema_decay", 0.0)
    if not 0.0 <= ema_decay < 1.0:
        raise ValueError("--ema-decay must be in [0, 1)")
    gate, kl = getattr(args, "cls_gate", "none"), getattr(args, "kl_settle_weight", 0.0)
    scales, registers = getattr(args, "loop_scales", False), getattr(args, "registers", 0)
    distill = getattr(args, "distill", "none")
    looped_options = {"--cls-gate": gate != "none", "--kl-settle-weight": kl != 0.0, "--loop-scales": scales,
                      "--registers": registers != 0, "--distill": distill != "none"}
    for flag, on in looped_options.items():
        if on and args.model != "unroll":
            raise ValueError(f"{flag} works with --model unroll only")
    if kl < 0:
        raise ValueError("--kl-settle-weight must be >= 0")
    if registers < 0:
        raise ValueError("--registers must be >= 0")
    if kl > 0 or distill != "none":
        name = "--kl-settle-weight" if kl > 0 else "--distill"
        if args.readout_loss != "none" or args.random_loops or args.center_loss_weight > 0:
            raise ValueError(f"{name} adds to the final-only loss: drop --readout-loss, --random-loops and "
                             "--center-loss-weight")
    if kl > 0 and distill != "none":
        raise ValueError("pick one of --kl-settle-weight (T42) and --distill (T33)")
    if distill != "none":
        if not getattr(args, "teacher_checkpoint", None):
            raise ValueError("--distill needs --teacher-checkpoint")
        if gate != "none" or scales or registers:
            raise ValueError("--distill works with the plain 2+r loop only (no --cls-gate, --loop-scales, --registers)")


def coverage_eta(model: nn.Module) -> float | None:
    """Current eta of a coverage-mask model (T14), None for every other model."""
    body = getattr(model.blocks, "body", None)
    eta = getattr(body, "eta", None)
    return None if eta is None else eta.item()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_lr(step, total, warmup, base_lr):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1 + math.cos(math.pi * progress))


def is_lora_param(name: str) -> bool:
    """True for the per-loop LoRA factors of `LoRALoopBlocks` (`blocks.lora_A.*`, `blocks.lora_B.*`)."""
    return "lora_A" in name or "lora_B" in name


def make_param_groups(
    model: nn.Module, lr: float, head_lr: float | None = None, lora_lr: float | None = None
) -> list[dict]:
    """Optimizer param groups. With `head_lr` / `lora_lr`, the classifier head / LoRA factors get their own lr;
    with neither, one group.

    Each group stores `base_lr` so the cosine schedule scales every group from its own starting lr.
    """
    if head_lr is None and lora_lr is None:
        return [{"params": list(model.parameters()), "lr": lr, "base_lr": lr}]
    head_ids = {id(p) for p in model.get_classifier().parameters()} if head_lr is not None else set()
    body, head, lora = [], [], []
    for name, p in model.named_parameters():
        if id(p) in head_ids:
            head.append(p)
        elif lora_lr is not None and is_lora_param(name):
            lora.append(p)
        else:
            body.append(p)
    if lora_lr is not None and not lora:
        raise ValueError("--lora-lr was given but the model has no LoRA parameters (use it with --model lora)")
    groups = [(body, lr), (head, head_lr), (lora, lora_lr)]
    return [{"params": ps, "lr": g_lr, "base_lr": g_lr} for ps, g_lr in groups if ps]


@torch.no_grad()
def evaluate(model, loader, device, use_amp, criterion):
    """Test accuracy (%) and mean loss (same criterion as training, so the two losses are comparable)."""
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=use_amp):
            logits = model(x)
            loss_sum += criterion(logits, y).item() * y.numel()
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total, loss_sum / total


@torch.no_grad()
def evaluate_per_loop(model, loader, device, use_amp) -> list[float]:
    """Test accuracy (%) of the readout after every body loop (T13; the last entry is the normal test accuracy)."""
    model.eval()
    correct, total = None, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=use_amp):
            logits = per_loop_logits(model, x)
        hits = torch.stack([(step.argmax(1) == y).sum() for step in logits]).cpu()
        correct = hits if correct is None else correct + hits
        total += y.numel()
    return [round(100.0 * c / total, 2) for c in correct.tolist()]


def forward_and_loss(model, x, y, criterion, readout: str,
                     cls_update: str = "none") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(final logits, training loss, CE of the final logits). With `readout` != "none" the loss covers the readout
    after every body loop (src.per_loop_readout); the final logits are still the normal model output. With
    `cls_update` != "none" (T17) the term on successive CLS updates (src.cls_update_loss) is added."""
    if readout == "none":
        if cls_update != "none":
            raise ValueError("--cls-update-loss needs a --readout-loss (T17 adds it to the per-loop loss)")
        logits = model(x)
        loss = criterion(logits, y)
        return logits, loss, loss
    logits_per_loop, cls_states = per_loop_logits_and_cls(model, x)
    logits = logits_per_loop[-1]
    loss = readout_loss(logits_per_loop, y, readout)
    if cls_update != "none":
        loss = loss + cls_update_penalty(cls_states, cls_update)
    return logits, loss, criterion(logits, y)


def forward_and_center_loss(model, x, y, criterion, readout: str, prototypes: torch.Tensor,
                            alpha: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """T30 step: (final logits, loss, CE of the final logits, center term (detached), z_L (detached)).

    loss = the per-loop readout loss, plus alpha * center loss when alpha > 0 (alpha = 0 leaves the T13 loss as is)."""
    logits_per_loop, cls_states = per_loop_logits_and_cls(model, x)
    logits = logits_per_loop[-1]
    loss = readout_loss(logits_per_loop, y, readout)
    features = loop_features(model, cls_states)
    center = center_loss(features, y, prototypes)
    if alpha > 0:
        loss = loss + alpha * center
    return logits, loss, criterion(logits, y), center.detach(), features[-1].detach()


def forward_random_loops(model, x, y, criterion, n_loops: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """T31 step: the body run `n_loops` times, final-only loss; same return shape as `forward_and_loss`."""
    logits = forward_loops(model, x, n_loops)
    loss = criterion(logits, y)
    return logits, loss, loss


def main():
    from src.train_core import run_training  # imported here: train_core imports helpers from this module
    args = parse_args()
    check_options(args)
    run_training(args)


if __name__ == "__main__":
    main()
