"""T43 analysis (no training): does the learned CLS gate give a stop signal that beats fixed depth?

Per arm: loads the trained checkpoint (strict), stores per-loop logits and alpha on the CIFAR-100 test set and the
5,000 held-out train images, then reports final top-1 (raw here, EMA from the training log), alpha per loop (mean,
std, 10th / 90th percentile), AUROC of -alpha_t and of max confidence for "the loop-t answer is right", the exit
curve and its chosen cutoff, and the scoreboard plot. Results go to results/ first, then are appended to the
training run in MLflow (found by tags).

    CUDA_VISIBLE_DEVICES=3 .venv/bin/python tasks/T43_cls_gate/analyse_gate.py --arm a [--limit 512 --no-mlflow]
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exit_rule as er  # noqa: E402

from src.cls_gate import find_gate  # noqa: E402
from src.mlflow_log import append_analysis  # noqa: E402

TASK_DIR = Path(__file__).resolve().parent
RESULTS = TASK_DIR / "results"
ARMS = {"a": "T43-a_gate_literal_30ep.pt", "b": "T43-b_gate_whole_30ep.pt", "c": "T43-c_gate_mlp_only_30ep.pt"}
FLAT_SPREAD = 0.02  # alpha "flat": 10th to 90th percentile within this at every loop


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--arm", choices=sorted(ARMS), required=True)
    p.add_argument("--data-root", default="data")
    p.add_argument("--batch-size", type=int, default=250)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="smoke: first N test and held-out images, no checks")
    p.add_argument("--no-mlflow", action="store_true")
    return p.parse_args()


def alpha_stats(alpha: torch.Tensor) -> dict[str, dict[int, float]]:
    """Per loop t: mean, std, 10th and 90th percentile of alpha over images."""
    q = torch.quantile(alpha, torch.tensor([0.1, 0.9]), dim=1)
    loops = range(1, alpha.shape[0] + 1)
    return {"alpha_mean": dict(zip(loops, alpha.mean(1).tolist())), "alpha_std": dict(zip(loops, alpha.std(1).tolist())),
            "alpha_p10": dict(zip(loops, q[0].tolist())), "alpha_p90": dict(zip(loops, q[1].tolist()))}


def alpha_plot(path: Path, arm: str, stats: dict) -> None:
    """Mean alpha per loop with the 10th-90th percentile band."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    loops = sorted(stats["alpha_mean"])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.fill_between(loops, [stats["alpha_p10"][t] for t in loops], [stats["alpha_p90"][t] for t in loops], alpha=0.3,
                    label="10th to 90th percentile of images")
    ax.plot(loops, [stats["alpha_mean"][t] for t in loops], "o-", label="mean over test images")
    ax.set_xlabel("Loop t (application of the looped block)")
    ax.set_ylabel("Gate alpha (0 = take no update, 1 = full update)")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"T43-{arm}: gate alpha per loop (CIFAR-100 test)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Collect outputs, analyse, write files, append to MLflow."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = er.load_trained(er.CHECKPOINT_DIR / ARMS[args.arm], device)
    gate = find_gate(model)
    if gate is None:
        raise SystemExit(f"checkpoint {ARMS[args.arm]} has no CLS gate")
    test_idx = list(range(args.limit)) if args.limit else None
    test = er.collect(model, er.eval_loader(model, "validation", args.data_root, args.batch_size, args.num_workers,
                                            test_idx), device, gate)
    heldout = er.collect(model, er.eval_loader(model, "train", args.data_root, args.batch_size, args.num_workers,
                                               er.heldout_indices(args.limit)), device, gate)
    test_correct, heldout_correct = er.correct_per_loop(test["logits"], test["labels"]), \
        er.correct_per_loop(heldout["logits"], heldout["labels"])
    loop_top1 = er.fixed_depth(test_correct)
    check = er.logged_check(loop_top1[-1], RESULTS / f"unroll_T43-{args.arm}-s0.json") if not args.limit else None
    if check is not None and not check["passed"]:
        raise SystemExit(f"loop-10 top-1 {check['ours']} != logged {check['logged_final_test_acc']}: wrong checkpoint?")

    stats = alpha_stats(test["alpha"])
    flat = all(stats["alpha_p90"][t] - stats["alpha_p10"][t] < FLAT_SPREAD for t in stats["alpha_mean"])
    auroc_alpha, pooled_alpha = er.auroc_per_loop(-test["alpha"], test_correct)
    auroc_conf, pooled_conf = er.auroc_per_loop(er.max_confidence(test["logits"]), test_correct)
    result = er.sweep(heldout["alpha"], heldout_correct, test["alpha"], test_correct, first_loop=1)
    chosen = result["chosen"]
    oracle = er.oracle_points(test_correct)

    suffix = f"T43-{args.arm}" + ("_smoke" if args.limit else "")
    RESULTS.mkdir(exist_ok=True)
    alpha_png, board_png = RESULTS / f"alpha_{suffix}.png", RESULTS / f"scoreboard_{suffix}.png"
    alpha_plot(alpha_png, args.arm, stats)
    er.scoreboard_plot(board_png, f"T43-{args.arm}: exit when alpha < cutoff vs fixed depth", "alpha", result,
                       oracle, er.t35_stored_curve())
    summary = {"arm": args.arm, "checkpoint": ARMS[args.arm], "n_test": len(test["labels"]),
               "n_heldout": len(heldout["labels"]), "logged_check": check, "loop_test_acc": loop_top1,
               **stats, "alpha_flat": flat, "auroc_alpha_t": auroc_alpha, "auroc_alpha_pooled": pooled_alpha,
               "auroc_maxconf_t": auroc_conf, "auroc_maxconf_pooled": pooled_conf, "exit": result,
               "oracle_curve": oracle}
    json_path = RESULTS / f"gate_analysis_{suffix}.json"
    json_path.write_text(json.dumps(summary, indent=1))
    print(f"[T43-{args.arm}] loop top-1 {[round(v, 2) for v in loop_top1]}; alpha mean "
          f"{[round(v, 3) for v in stats['alpha_mean'].values()]}{' (FLAT: gate learned nothing)' if flat else ''}; "
          f"AUROC alpha {pooled_alpha} vs maxconf {pooled_conf}; chosen tau {chosen['tau']:.4f}: test "
          f"{chosen['test_top1']:.2f}% at {chosen['test_mean_loops']:.2f} loops (gain {chosen['test_gain']:+.2f})",
          flush=True)
    if not args.no_mlflow and not args.limit:
        loop = {t + 1: v for t, v in enumerate(loop_top1)}
        append_analysis("T43", args.arm, {**stats, "loop_test_acc": loop, "auroc_alpha_t": auroc_alpha,
                                          "auroc_maxconf_t": auroc_conf},
                        {"auroc_alpha_pooled": pooled_alpha, "auroc_maxconf_pooled": pooled_conf,
                         "exit_tau": chosen["tau"], "exit_test_top1": chosen["test_top1"],
                         "exit_mean_loops": chosen["test_mean_loops"], "exit_gain_vs_fixed": chosen["test_gain"]},
                        [alpha_png, board_png, json_path])


if __name__ == "__main__":
    main()
