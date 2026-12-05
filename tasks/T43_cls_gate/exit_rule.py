"""Shared by T43 (gate alpha) and T42 (KL settle): per-loop outputs of a trained 2+10 model, a "stop when the signal
drops below a cutoff" exit rule, AUROC, fixed-depth and oracle curves, and the scoreboard plot.

A readiness signal s (L, N) is LOW when an image is ready to stop (alpha near 0; KL between loops near 0). The exit
rule with cutoff tau stops each image at the first loop t >= first_loop with s_t < tau (loop L if never) and answers
with the loop-t readout. The cutoff is picked on held-out TRAIN images (seen in training, so "optimistic"): the tau
whose held-out point beats fixed depth at the same mean loops by the most. "Fixed depth at m mean loops" is the best
mix of fixed depths (stop a share of images at loop j and the rest at loop k): the upper concave envelope of the
points (k, top-1 at loop k). Plain interpolation between neighbouring loops would be wrong when per-loop top-1 is not
monotone (final-only training: loop 9 can be ~0 % while loops 8 and 10 are not), and would hand any rule a fake win.
The test set is only scored, never used to pick anything.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from timm.data import create_dataset, create_transform, resolve_data_config
from torch import nn
from torch.utils.data import DataLoader, Subset

REPO = Path(__file__).resolve().parents[2]
TASKS = REPO / "tasks"
for path in (REPO, TASKS / "T35_halting_headroom", TASKS / "T5_cls_svd_per_block", TASKS / "T13_per_loop_readout_loss"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from halting import auroc, correct_per_loop, first_correct_loop, oracle_curve  # noqa: E402

from src.models import build  # noqa: E402
from src.per_loop_readout import per_loop_logits  # noqa: E402

HELDOUT_IDX = TASKS / "T43_cls_gate" / "heldout_train_idx.json"
T35_RESULTS = TASKS / "T35_halting_headroom" / "results" / "halting_headroom.json"
CHECKPOINT_DIR = Path("/storage/INSLAB/Data/nrs3qy/itertf-runs/checkpoints")
T11D_TOP1 = 73.79  # 3-seed mean
WIN_BAR = 0.8  # points: a rule wins only where it beats fixed depth by more than this
LOGGED_TOLERANCE = 0.05  # points: loop-L top-1 here vs the training log's final_test_acc


def load_trained(path: str | Path, device: torch.device) -> nn.Module:
    """A trained model rebuilt from the name and kwargs stored in its checkpoint, strict load, eval mode."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = build(checkpoint["model"], pretrained=False, **checkpoint["model_kwargs"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).eval()


def eval_loader(model: nn.Module, split: str, data_root: str, batch_size: int, num_workers: int,
                indices: list[int] | None = None) -> DataLoader:
    """Non-augmented loader over a CIFAR-100 split ("validation" = the TEST set, timm's name), own dataset object."""
    dataset = create_dataset("torch/cifar100", root=data_root, split=split, download=True)
    dataset.transform = create_transform(**resolve_data_config({}, model=model), is_training=False)
    if indices is not None:
        dataset = Subset(dataset, indices)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available())


def heldout_indices(limit: int = 0) -> list[int]:
    """The 5,000 held-out train indices (first `limit` only, for smoke tests)."""
    indices = json.loads(HELDOUT_IDX.read_text())["indices"]
    return indices[:limit] if limit else indices


@torch.no_grad()
def collect(model: nn.Module, loader: DataLoader, device: torch.device, gate: nn.Module | None = None) -> dict:
    """Per-loop logits (L, N, classes) fp16, labels (N,) and, with a gate, alpha (L, N) fp32. AMP as in training."""
    logits, labels, alphas = [], [], []
    for images, targets in loader:
        if gate is not None:
            gate.trace = []
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            batch = per_loop_logits(model, images.to(device, non_blocking=True))
        logits.append(torch.stack([b.half().cpu() for b in batch]))
        labels.append(targets)
        if gate is not None:
            alphas.append(torch.stack([a.float().cpu() for a in gate.trace]))
            gate.trace = None
    out = {"logits": torch.cat(logits, dim=1), "labels": torch.cat(labels)}
    if gate is not None:
        out["alpha"] = torch.cat(alphas, dim=1)
    return out


def kl_between_loops(logits: torch.Tensor) -> torch.Tensor:
    """(L, N): KL(p_t || p_(t-1)) for t >= 2; row 0 (loop 1) is +inf (undefined, never 'ready')."""
    log_p = F.log_softmax(logits.float(), dim=-1)
    kl = (log_p[1:].exp() * (log_p[1:] - log_p[:-1])).sum(dim=-1)
    return torch.cat([torch.full_like(kl[:1], float("inf")), kl])


def max_confidence(logits: torch.Tensor) -> torch.Tensor:
    """(L, N) max softmax probability per loop."""
    return F.softmax(logits.float(), dim=-1).max(dim=-1).values


def auroc_per_loop(ready_score: torch.Tensor, correct: torch.Tensor) -> tuple[dict[int, float | None], float | None]:
    """AUROC of `ready_score` (HIGH = ready) for "loop-t answer is right", per loop t = 2..L and pooled (T35)."""
    per_loop = {t + 1: auroc(ready_score[t], correct[t]) for t in range(1, correct.shape[0])}
    pooled = auroc(ready_score[1:].reshape(-1), correct[1:].reshape(-1))
    return per_loop, pooled


def exit_point(signal: torch.Tensor, correct: torch.Tensor, tau: float, first_loop: int) -> tuple[float, float]:
    """(mean loops used, top-1 %) when each image stops at the first loop t >= first_loop with signal_t < tau."""
    n_loops = signal.shape[0]
    below = signal < tau
    below[: first_loop - 1] = False
    stop = torch.where(below.any(dim=0), below.float().argmax(dim=0), torch.full_like(below[0], n_loops - 1,
                                                                                     dtype=torch.long))
    hits = correct.gather(0, stop.unsqueeze(0)).squeeze(0)
    return float(stop.float().mean() + 1), 100.0 * float(hits.float().mean())


def fixed_depth(correct: torch.Tensor) -> list[float]:
    """Top-1 (%) when every image stops at loop k, k = 1..L."""
    return [100.0 * float(c.float().mean()) for c in correct]


def best_mix_envelope(curve: list[float]) -> tuple[list[float], list[float]]:
    """Upper concave envelope of the points (k, curve[k-1]), k = 1..L: the best top-1 any mix of fixed depths reaches
    at each mean loop count. Returns the envelope's corner points (x, y)."""
    hull: list[tuple[float, float]] = []
    for point in ((float(k), float(v)) for k, v in enumerate(curve, start=1)):
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (point[1] - y1) - (y2 - y1) * (point[0] - x1) >= 0:  # middle point is not above the chord
                hull.pop()
            else:
                break
        hull.append(point)
    return [x for x, _ in hull], [y for _, y in hull]


def fixed_at(curve: list[float], mean_loops: float) -> float:
    """Best fixed-depth mix top-1 at a fractional mean loop count (on the upper concave envelope)."""
    xs, ys = best_mix_envelope(curve)
    return float(np.interp(mean_loops, xs, ys))


def sweep(heldout_signal: torch.Tensor, heldout_correct: torch.Tensor, test_signal: torch.Tensor,
          test_correct: torch.Tensor, first_loop: int) -> dict:
    """Cutoffs = 1st..99th percentiles of the held-out signal (loops >= first_loop); exit points on both sets; the
    chosen cutoff (largest held-out gain over fixed depth) and its test point."""
    pool = heldout_signal[first_loop - 1:].reshape(-1).double().numpy()
    taus = np.percentile(pool[np.isfinite(pool)], np.arange(1, 100)).tolist()
    fixed_heldout, fixed_test = fixed_depth(heldout_correct), fixed_depth(test_correct)
    points = []
    for tau in taus:
        h_loops, h_top1 = exit_point(heldout_signal, heldout_correct, tau, first_loop)
        t_loops, t_top1 = exit_point(test_signal, test_correct, tau, first_loop)
        points.append({"tau": tau, "heldout_mean_loops": h_loops, "heldout_top1": h_top1,
                       "heldout_gain": h_top1 - fixed_at(fixed_heldout, h_loops),
                       "test_mean_loops": t_loops, "test_top1": t_top1,
                       "test_gain": t_top1 - fixed_at(fixed_test, t_loops)})
    chosen = max(points, key=lambda p: p["heldout_gain"])
    return {"points": points, "chosen": chosen, "fixed_heldout": fixed_heldout, "fixed_test": fixed_test}


def oracle_points(correct: torch.Tensor) -> list[list[float]]:
    """T35's best-case early stopping curve [(mean loops, top-1 %)] on these outputs."""
    return [[round(x, 5), round(y, 3)] for x, y in oracle_curve(first_correct_loop(correct))]


def t35_stored_curve() -> list[list[float]]:
    """T35's stored oracle curve (computed on the T31-a model)."""
    return json.loads(T35_RESULTS.read_text())["oracle"]["curve"]


def scoreboard_plot(path: Path, title: str, signal_name: str, result: dict, oracle: list, t35: list) -> None:
    """x = mean loops per image, y = test top-1: exit curve, fixed depth, oracle (this model), T35 oracle (dashed)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    pts = sorted(result["points"], key=lambda p: p["test_mean_loops"])
    ax.plot([p["test_mean_loops"] for p in pts], [p["test_top1"] for p in pts], ".-", label=f"exit on {signal_name}")
    fixed = result["fixed_test"]
    ax.plot(range(1, len(fixed) + 1), fixed, "s", label="fixed depth (stop every image at loop k)")
    env_x, env_y = best_mix_envelope(fixed)
    ax.plot(env_x, env_y, "-", color="C1", label="best mix of fixed depths (the bar to beat)")
    ax.plot([p[0] for p in oracle], [p[1] for p in oracle], "-", label="best case (T35 oracle, this model)")
    ax.plot([p[0] for p in t35], [p[1] for p in t35], "--", color="grey", label="T35 (T31-a model)")
    chosen = result["chosen"]
    ax.plot(chosen["test_mean_loops"], chosen["test_top1"], "r*", markersize=14,
            label=f"chosen cutoff (held-out): {chosen['test_top1']:.2f}% at {chosen['test_mean_loops']:.2f} loops")
    ax.set_xlabel("Mean loops used per image (compute)")
    ax.set_ylabel("Top-1 (%) on CIFAR-100 test")
    ax.set_xlim(1, len(fixed))
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def logged_check(top1_last: float, results_json: Path) -> dict:
    """Loop-L top-1 from these outputs vs the training log's final_test_acc (the model-loaded-right check)."""
    logged = json.loads(results_json.read_text())
    diff = abs(top1_last - logged["final_test_acc"])
    return {"ours": round(top1_last, 2), "logged_final_test_acc": logged["final_test_acc"],
            "final_ema_test_acc": logged.get("final_ema_test_acc"), "abs_diff": round(diff, 3),
            "passed": diff <= LOGGED_TOLERANCE}
