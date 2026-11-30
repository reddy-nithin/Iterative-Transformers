"""T39 accuracy vs block passes: 3W line (2+r) and 4W line (3+r), with the 12-block ViT-Tiny and target lines.

Saves results/acc_vs_T.png and prints the README table numbers and the decision-line numbers.

Run from the repo root:  .venv/bin/python tasks/T39_p_vs_t_sweep/plot.py
"""
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TASK_DIR = Path(__file__).resolve().parent
RESULTS = TASK_DIR / "results"
TASKS = TASK_DIR.parent
VIT12_ACC = 85.08          # 12-block ViT-Tiny, T = 12 (T37)
TARGET_ACC = VIT12_ACC - 5  # agreed target, 80.08
SEED_BAND = 0.8            # largest seed spread (T15)

# (layout, h, r, source task, JSON path)
LINES = {
    "3W (3 blocks, 1.54M params)": ("#1f77b4", [
        ("2+1", 2, 1, "T36-a", TASKS / "T36_truncation_controls/results/unroll_T36-a.json"),
        ("2+2", 2, 2, "T39-a", RESULTS / "unroll_T39-a.json"),
        ("2+4", 2, 4, "T36-b", TASKS / "T36_truncation_controls/results/unroll_T36-b.json"),
        ("2+8", 2, 8, "T39-b", RESULTS / "unroll_T39-b.json"),
        ("2+10", 2, 10, "T11-d", TASKS / "T11_pretrained_hbt_body_sweep/results/unroll_T11-d.json"),
        ("2+16", 2, 16, "T39-c", RESULTS / "unroll_T39-c.json"),
    ]),
    "4W (4 blocks, 1.98M params)": ("#d62728", [
        ("3+1", 3, 1, "T39-d", RESULTS / "unroll_T39-d.json"),
        ("3+2", 3, 2, "T39-e", RESULTS / "unroll_T39-e.json"),
        ("3+4", 3, 4, "T39-f", RESULTS / "unroll_T39-f.json"),
        ("3+8", 3, 8, "T39-g", RESULTS / "unroll_T39-g.json"),
        ("3+9", 3, 9, "T18 n=4", TASKS / "T18_unroll_curve_30ep/results/unroll_T18-n4.json"),
    ]),
}

log = logging.getLogger("t39_plot")


def load_run(path: Path) -> dict:
    """Load one src.train results JSON; raise if it is missing or has no 30-epoch history."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing")
    data = json.loads(path.read_text())
    if len(data.get("history", [])) != 30:
        raise ValueError(f"{path}: expected 30 epochs of history, got {len(data.get('history', []))}")
    return data


def summarize(layout: str, h: int, r: int, source: str, data: dict) -> dict:
    """Return (and log) the README table row for one run."""
    hist = data["history"]
    best_acc, best_ep = max((row["test_acc"], row["epoch"]) for row in hist)
    row = {"layout": layout, "P": h + 1, "T": h + r, "r": r, "params": data["params"], "gflops": data["gflops"],
           "acc30": hist[-1]["test_acc"], "best": best_acc, "best_ep": best_ep, "source": source}
    log.info("| %s | %dW | %s | %d | %.2f | %.2f | %.2f (%d) | %s |", layout, row["P"], f"{row['params']:,}",
             row["T"], row["gflops"], row["acc30"], best_acc, best_ep, source)
    return row


def decision_lines(rows: dict) -> None:
    """Log the numbers behind the decision lines fixed in advance (top-1 at epoch 30)."""
    acc = {row["layout"]: row["acc30"] for line in rows.values() for row in line}
    log.info("Looping buys %.2f pt at 3W (2+10 - 2+1)", acc["2+10"] - acc["2+1"])
    log.info("Looping buys %.2f pt at 4W (3+9 - 3+1)", acc["3+9"] - acc["3+1"])
    for name, line in rows.items():
        best = max(row["acc30"] for row in line)
        sat = min(row["r"] for row in line if row["acc30"] >= best - SEED_BAND)
        log.info("Saturation loop count %s: r = %d (best %.2f)", name, sat, best)
    log.info("Exchange rate at T = 4 (3+1 - 2+2): %.2f pt", acc["3+1"] - acc["2+2"])
    log.info("3+8 (T=11) - 2+8 (T=10): %.2f pt", acc["3+8"] - acc["2+8"])


def main() -> None:
    """Load all 11 layouts, print the table and decision numbers, save the plot."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fig, ax = plt.subplots(figsize=(8, 5))
    rows = {}
    for name, (color, runs) in LINES.items():
        line = [summarize(lay, h, r, src, load_run(path)) for lay, h, r, src, path in runs]
        rows[name] = line
        ts, accs = [row["T"] for row in line], [row["acc30"] for row in line]
        ax.plot(ts, accs, "o-", color=color, label=name)
        for row in line:
            ax.annotate(row["layout"], (row["T"], row["acc30"]), textcoords="offset points",
                        xytext=(0, 7 if color == "#d62728" else -13), ha="center", fontsize=8, color=color)
    decision_lines(rows)
    ax.axhline(VIT12_ACC, ls="--", color="black", lw=1, label=f"12-block ViT-Tiny, T = 12 (T37, {VIT12_ACC})")
    ax.axhline(TARGET_ACC, ls="--", color="#999999", lw=1, label=f"Target: 12-block minus 5 pt ({TARGET_ACC:.2f})")
    ax.set_xlabel("Block passes per image (T = distinct blocks before the loop + loop count)")
    ax.set_ylabel("Top-1 accuracy (%) on CIFAR-100 test, epoch 30")
    ax.set_xticks(range(2, 20, 2))
    ax.set_ylim(64, 87)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("T39: fixed memory, more loops (h+r layouts; 30 ep, seed 0, T11-d recipe)")
    fig.tight_layout()
    out = RESULTS / "acc_vs_T.png"
    fig.savefig(out, dpi=150)
    log.info("saved %s", out)


if __name__ == "__main__":
    main()
