"""T46 extra: CLS as an arrow. For T31-a (2+1*), per loop and per test image, measure
  - the length of the raw CLS vector |x_t| (what the loop makes), and
  - the direction of the normed CLS z_t = norm(x_t)[:, 0] (what the classifier reads), as
    the angle turned since the previous loop and the angle left to the loop-20 direction.
Then draw the medians as arrows from the origin: angle = angle to the loop-20 direction, length = |x_t|.

No training; forward passes only. Run from the repo root:
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venv/bin/python tasks/T46_what_stops_after_loop4/cls_arrows.py
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

TASK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TASK_DIR))
from cls_change import MODELS, OLD_CKPT_DIR, eval_loader, load_trained  # noqa: E402

from src.per_loop_readout import embed, split_loop  # noqa: E402


@torch.no_grad()
def collect_cls(model, loader, device, n_loops: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw CLS x_t and normed CLS z_t for t = 0 (input to loop 1) .. n_loops, shape (L + 1, N, D)."""
    head, body, _, _ = split_loop(model)
    raws, normed = [], []
    for images, _ in loader:
        x = embed(model, images.to(device, non_blocking=True))
        for block in head:
            x = block(x)
        r, z = [x[:, 0].float().cpu()], [model.norm(x)[:, 0].float().cpu()]
        for _ in range(n_loops):
            x = body(x)
            r.append(x[:, 0].float().cpu())
            z.append(model.norm(x)[:, 0].float().cpu())
        raws.append(torch.stack(r))
        normed.append(torch.stack(z))
    return torch.cat(raws, dim=1), torch.cat(normed, dim=1)


def degrees(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.rad2deg(torch.arccos(F.cosine_similarity(a, b, dim=-1).clamp(-1.0, 1.0)))


def summarise(raw: torch.Tensor, z: torch.Tensor) -> list[dict]:
    length = raw.norm(dim=-1)                                  # (L+1, N)
    to_final = degrees(z, z[-1].unsqueeze(0).expand_as(z))     # (L+1, N)
    rows = []
    for t in range(raw.shape[0]):
        step = degrees(z[t], z[t - 1]) if t else None
        q = lambda v, p: float(torch.quantile(v, p))  # noqa: E731
        rows.append({
            "loop": t,
            "length_median": q(length[t], 0.5), "length_p10": q(length[t], 0.1), "length_p90": q(length[t], 0.9),
            "turn_deg_mean": None if step is None else float(step.mean()),
            "turn_deg_median": None if step is None else q(step, 0.5),
            "turn_deg_p10": None if step is None else q(step, 0.1),
            "turn_deg_p90": None if step is None else q(step, 0.9),
            "to_final_deg_median": q(to_final[t], 0.5),
        })
    return rows


def plot_arrows(rows: list[dict], out: Path, n_test: int) -> None:
    cmap = plt.get_cmap("viridis")
    last = rows[-1]["loop"]
    max_len = max(r["length_median"] for r in rows[1:])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.2))
    for ax, use_length in ((ax1, True), (ax2, False)):
        for r in rows[1:]:
            t = r["loop"]
            theta = np.deg2rad(r["to_final_deg_median"])
            length = r["length_median"] if use_length else 1.0
            color = "tab:red" if t <= 4 else cmap(0.15 + 0.8 * (t - 5) / max(1, last - 5))
            ax.annotate("", xy=(length * np.cos(theta), length * np.sin(theta)), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, shrinkA=0, shrinkB=0))
            labelled = (1, 2, 3, 4, 5, 10, last) if not use_length else (2, 4, 5, 10, last)
            if t in labelled:
                ax.text(length * np.cos(theta) + 0.012 * (max_len if use_length else 1.0),
                        length * np.sin(theta), f"loop {t}", fontsize=8, color=color, va="center")
        ax.axhline(0, color="grey", lw=0.8, ls="--")
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)
    ax1.set_xlim(-0.02 * max_len, 1.15 * max_len)
    ax1.set_ylim(-0.02 * max_len, 0.3 * max_len)
    ax1.set_xlabel("along the loop-20 direction (CLS length units)")
    ax1.set_ylabel("away from the loop-20 direction")
    ax1.set_title("Raw CLS (what the loop makes):\nangle = direction, arrow length = CLS length")
    ax2.set_xlim(-0.05, 1.25)
    ax2.set_ylim(-0.03, 1.02)
    ax2.set_xlabel("along the loop-20 direction")
    ax2.set_title("After the final LayerNorm (what the classifier reads):\nsame angles, length removed")
    fig.suptitle(f"T31-a (2+1*, random-loop training): CLS as an arrow, median over {n_test:,} CIFAR-100 test "
                 "images.\nRed = loops 1 to 4; dark blue to yellow = loops 5 to 20. Dashed line = where CLS points at loop 20. "
                 "Drawn flat on one plane: each arrow's angle to the dashed line is the real median angle.",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out}", flush=True)


def plot_angle_length(rows: list[dict], out: Path) -> None:
    loops = [r["loop"] for r in rows[1:]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
    med = [r["turn_deg_median"] for r in rows[1:]]
    ax1.fill_between(loops, [r["turn_deg_p10"] for r in rows[1:]], [r["turn_deg_p90"] for r in rows[1:]],
                     color="C0", alpha=0.2, label="middle 80% of images")
    ax1.plot(loops, med, "o-", color="C0", ms=4, label="median image")
    for t in (2, 5, 10):
        ax1.annotate(f"{med[t - 1]:.1f} deg", (t, med[t - 1]), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax1.axvline(4.5, color="grey", ls=":", lw=1)
    ax1.set_xlabel("Loop t")
    ax1.set_ylabel("Degrees the classifier's view turns this loop\n(angle between normed CLS at t-1 and t)")
    ax1.set_title("Direction: how much CLS turns per loop")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    ax2.fill_between([r["loop"] for r in rows], [r["length_p10"] for r in rows], [r["length_p90"] for r in rows],
                     color="C1", alpha=0.2, label="middle 80% of images")
    ax2.plot([r["loop"] for r in rows], [r["length_median"] for r in rows], "o-", color="C1", ms=4,
             label="median image")
    ax2.axvline(4.5, color="grey", ls=":", lw=1)
    ax2.set_xlabel("Loop t (0 = input to the first loop)")
    ax2.set_ylabel("Length of the raw CLS vector |CLS_t|")
    ax2.set_title("Length: how long CLS is after each loop")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="T31-a", choices=list(MODELS))
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--out-dir", default=str(TASK_DIR / "results"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = MODELS[args.model]
    model = load_trained(OLD_CKPT_DIR / spec["checkpoint"], device).float().eval()
    loader = eval_loader(model, "validation", args.data_root, args.batch_size, args.num_workers, None)
    raw, z = collect_cls(model, loader, device, spec["loops"])
    rows = summarise(raw, z)
    out = Path(args.out_dir)
    (out / f"cls_arrows_{args.model}.json").write_text(json.dumps({"model": args.model, "n_test": raw.shape[1],
                                                                  "per_loop": rows}, indent=1))
    plot_arrows(rows, out / f"{args.model}_cls_arrows.png", raw.shape[1])
    plot_angle_length(rows, out / f"{args.model}_cls_angle_length.png")
    for r in rows:
        print(r["loop"], round(r["length_median"], 2), r["turn_deg_median"] and round(r["turn_deg_median"], 2),
              r["turn_deg_mean"] and round(r["turn_deg_mean"], 2), round(r["to_final_deg_median"], 2))


if __name__ == "__main__":
    main()
