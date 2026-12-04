"""The training loop shared by src.train, src.train_h and (later) src.tune."""
import argparse
import json
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.data import make_loaders
from src.metrics import count_gflops, count_params, measure_throughput
from src.mlflow_log import NullTracker, start_tracking
from src.models import NUM_CLASSES, build
from src.center_loss import ema_update
from src.cls_gate import find_gate
from src.distill import TEACHER_ACC_TOLERANCE, TEACHER_EXPECTED_ACC, Distiller, load_teacher
from src.ema import make_ema
from src.kl_settle import forward_kl_settle
from src.random_loops import sample_loops
from src.train import (CENTER_WARMUP_EPOCHS, cosine_lr, coverage_eta, evaluate, evaluate_per_loop,
                       forward_and_center_loss, forward_and_loss, forward_random_loops, make_param_groups,
                       model_kwargs, save_checkpoint, set_seed)

METRIC_PREFIXES = ("test", "val")


def evaluate_keeping_rng(model, loader, device, use_amp, criterion) -> tuple[float, float]:
    """`evaluate`, with the CPU random state put back afterwards. Iterating a DataLoader draws a seed from it, so an
    extra evaluation (EMA weights, teacher check) would otherwise shift every later shuffle and augmentation; with
    this, the raw-weights training run is the same with or without the extra evaluation."""
    state = torch.get_rng_state()
    try:
        return evaluate(model, loader, device, use_amp, criterion)
    finally:
        torch.set_rng_state(state)


def make_distiller(args, device, val_loader, use_amp, criterion, prefix: str) -> tuple[Distiller | None, float | None]:
    """(Distiller, teacher accuracy) for --distill, or (None, None). Full-data runs stop unless the teacher scores
    TEACHER_EXPECTED_ACC (T37-a) within TEACHER_ACC_TOLERANCE."""
    if getattr(args, "distill", "none") == "none":
        return None, None
    teacher = load_teacher(args.teacher_checkpoint, device)
    teacher_acc, _ = evaluate_keeping_rng(teacher, val_loader, device, use_amp, criterion)
    print(f"[distill] teacher {args.teacher_checkpoint}: {prefix} top-1 {teacher_acc:.2f}", flush=True)
    if not args.subset and abs(teacher_acc - TEACHER_EXPECTED_ACC) > TEACHER_ACC_TOLERANCE:
        raise RuntimeError(f"teacher {prefix} top-1 {teacher_acc:.2f} is not {TEACHER_EXPECTED_ACC} +- "
                           f"{TEACHER_ACC_TOLERANCE}: wrong checkpoint or data; stopping before training")
    distiller = Distiller(args.distill, teacher, weight=args.distill_weight, tau=args.distill_tau,
                          cls_weight=args.path_cls_weight, beta=args.path_beta)
    return distiller, teacher_acc


def run_training(
    args: argparse.Namespace,
    *,
    loaders: tuple | None = None,
    on_epoch: Callable[[dict], bool | None] | None = None,
    metric_prefix: str = "test",
) -> dict:
    """Train one model from `args` and return the `info` dict that is also written to the results JSON.

    args: the Namespace `src.train.parse_args` returns, already checked by `check_options`; it is not changed.
    loaders: (train_loader, eval_loader) to use instead of `make_loaders` (tune.py passes its own 45k/5k split).
    on_epoch: called once per epoch with a copy of that epoch's record, after the results JSON and checkpoint are
        written; a truthy return stops training early (the end-of-training steps still run, no exception).
    metric_prefix: "test" (default, names as always) or "val" (eval numbers saved as val_*, never test_*).
    """
    if metric_prefix not in METRIC_PREFIXES:
        raise ValueError(f"metric_prefix must be one of {METRIC_PREFIXES}, got {metric_prefix!r}")
    p = metric_prefix
    name = f"{args.model}{args.tag}"
    tracker = start_tracking(args, name)  # before set_seed: MLflow start-up cannot shift the training random numbers
    try:
        return train_tracked(args, tracker, name, loaders, on_epoch, p)
    except BaseException:
        tracker.end_if_unfinished()  # a crashed job must not leave its MLflow run open for the next multirun job
        raise


def train_tracked(args: argparse.Namespace, tracker: NullTracker, name: str, loaders: tuple | None,
                  on_epoch: Callable[[dict], bool | None] | None, p: str) -> dict:
    """The body of `run_training` once MLflow tracking has started (see there for the arguments)."""
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build(args.model, **model_kwargs(args)).to(device)
    if loaders is None:
        loaders = make_loaders(model, args.data_root, args.batch_size, args.num_workers, args.subset, args.seed)
    train_loader, val_loader = loaders

    info = {
        "args": vars(args),
        "device": str(device),
        "params": count_params(model),
        "gflops": count_gflops(model, device),
        "throughput_img_s": measure_throughput(model, device),
    }
    print(f"[{name}] params={info['params']:,} GFLOPs={info['gflops']:.2f} "
          f"throughput={info['throughput_img_s']:.0f} img/s", flush=True)
    tracker.log_info(info)

    groups = make_param_groups(model, args.lr, args.head_lr, args.lora_lr)
    print(f"[{name}] param groups: " + ", ".join(
        f"{sum(p.numel() for p in g['params']):,} @ lr {g['base_lr']:g}" for g in groups), flush=True)
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler(enabled=use_amp)
    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)

    use_center = args.center_loss_weight > 0
    kl_weight = getattr(args, "kl_settle_weight", 0.0)
    distiller, teacher_acc = make_distiller(args, device, val_loader, use_amp, criterion, p)
    if teacher_acc is not None:
        info[f"teacher_{p}_acc"] = teacher_acc
    ema = make_ema(model, getattr(args, "ema_decay", 0.0))
    gate = find_gate(model)
    prototypes = torch.zeros(NUM_CLASSES, model.embed_dim, device=device) if use_center else None
    loop_rng = np.random.default_rng(args.seed) if args.random_loops else None  # own stream: data order unchanged
    history, step = [], 0
    for epoch in range(args.epochs):
        model.train()
        t0, loss_sum, ce_final_sum = time.time(), 0.0, 0.0
        train_correct = train_seen = 0
        center_sum, loops_sum = 0.0, 0
        extra_sums, extra_counts = defaultdict(float), defaultdict(int)  # wave-4 per-batch numbers (T42, T33)
        alpha = (0.0 if epoch < CENTER_WARMUP_EPOCHS else args.center_loss_weight) if use_center else 0.0
        for x, y in train_loader:
            for g in opt.param_groups:
                g["lr"] = cosine_lr(step, total_steps, warmup_steps, g["base_lr"])
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=use_amp):
                if use_center:
                    logits, loss, ce_final, center, z_final = forward_and_center_loss(
                        model, x, y, criterion, args.readout_loss, prototypes, alpha)
                elif kl_weight > 0:
                    logits, loss, ce_final, extra = forward_kl_settle(model, x, y, criterion, kl_weight)
                elif distiller is not None:
                    logits, loss, ce_final, extra = distiller.step(model, x, y, criterion, step, total_steps)
                elif loop_rng is not None:
                    n_loops = sample_loops(loop_rng)
                    loops_sum += n_loops
                    logits, loss, ce_final = forward_random_loops(model, x, y, criterion, n_loops)
                else:
                    logits, loss, ce_final = forward_and_loss(model, x, y, criterion, args.readout_loss,
                                                         args.cls_update_loss)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema.update(model)
            if kl_weight > 0 or distiller is not None:
                for key, value in extra.items():
                    extra_sums[key] += value.item()
                    extra_counts[key] += 1
            if use_center:
                prototypes = ema_update(prototypes, z_final, y)
                center_sum += center.item()
            loss_sum += loss.item()
            ce_final_sum += ce_final.item()
            # running train acc: augmented batches, train mode, weights changing within the epoch (no extra pass)
            train_correct += (logits.argmax(1) == y).sum().item()
            train_seen += y.numel()
            step += 1
        acc, test_loss = evaluate(model, val_loader, device, use_amp, criterion)
        rec = {"epoch": epoch + 1, "train_loss": loss_sum / steps_per_epoch, f"{p}_loss": test_loss,
               "train_acc": 100.0 * train_correct / train_seen, f"{p}_acc": acc, "epoch_time_s": time.time() - t0,
               "lr": opt.param_groups[0]["lr"]}  # lr of the epoch's last step (first param group)
        eta = coverage_eta(model)
        if eta is not None:
            rec["eta"] = round(eta, 5)
        if args.readout_loss != "none":  # train_loss is then the per-loop loss; keep the final-output CE comparable
            rec["train_ce_final"] = ce_final_sum / steps_per_epoch
        if use_center:
            rec["center_alpha"] = alpha
            rec["train_center_loss"] = center_sum / steps_per_epoch  # unweighted, logged in every epoch
        if loop_rng is not None:
            rec["mean_train_loops"] = loops_sum / steps_per_epoch
        if kl_weight > 0:
            rec["train_ce_final"] = ce_final_sum / steps_per_epoch
        rec.update({key: extra_sums[key] / extra_counts[key] for key in extra_sums})
        if distiller is not None:
            if args.distill.startswith("path_tf") or args.distill == "path_full_readout":
                rec["tf_lambda"] = round(distiller.last_tf_lambda, 6)
            if args.distill.startswith("path_off"):
                rec["path_weight"] = round(distiller.last_path_weight, 6)
            rec[f"teacher_{p}_acc"] = teacher_acc
        if gate is not None:
            rec.update(gate.alpha_stats())
        if ema is not None:
            rec[f"ema_{p}_acc"], rec[f"ema_{p}_loss"] = evaluate_keeping_rng(ema.module, val_loader, device, use_amp,
                                                                             criterion)
        if (args.readout_loss != "none" or loop_rng is not None) and device.type == "cuda":
            rec["peak_mem_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
        history.append(rec)
        tracker.log_epoch(rec)
        print(f"[{name}] epoch {rec['epoch']}/{args.epochs} loss={rec['train_loss']:.4f} "
              f"test_loss={test_loss:.4f} train_acc={rec['train_acc']:.2f} "
              f"acc={acc:.2f} lr={rec['lr']:.2e} ({rec['epoch_time_s']:.0f}s)" + (f" eta={eta:.4f}" if eta is not None else ""),
              flush=True)
        # write every epoch so a crash / dropped session still leaves partial results
        info.update(history=history, **{f"final_{p}_acc": acc, f"best_{p}_acc": max(h[f"{p}_acc"] for h in history)})
        if ema is not None:
            info[f"final_ema_{p}_acc"] = rec[f"ema_{p}_acc"]
        (out_dir / f"{name}.json").write_text(json.dumps(info, indent=2))
        if args.save_checkpoint:
            extra = {"prototypes": prototypes.cpu()} if use_center else None
            save_checkpoint(args.save_checkpoint, model, args.model, model_kwargs(args), rec["epoch"], acc, extra,
                            score_key=f"{p}_acc")
        if on_epoch is not None and on_epoch(dict(rec)):
            info["stopped_early_at_epoch"] = rec["epoch"]
            (out_dir / f"{name}.json").write_text(json.dumps(info, indent=2))
            break
    if args.readout_loss != "none":
        info[f"per_loop_{p}_acc"] = evaluate_per_loop(model, val_loader, device, use_amp)
        print(f"[{name}] per-loop test acc: " + " ".join(
            f"{t}:{a:.2f}" for t, a in enumerate(info[f"per_loop_{p}_acc"], 1)), flush=True)
        (out_dir / f"{name}.json").write_text(json.dumps(info, indent=2))
    tracker.finish(info, out_dir / f"{name}.json")
    return info
