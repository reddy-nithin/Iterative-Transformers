"""T42 analysis (no training): does training with a KL settle term make "stop when the answer stops changing" work?

Per arm: loads the trained checkpoint (strict), stores per-loop logits on the CIFAR-100 test set and the 5,000
held-out train images (T43's list), then reports final top-1 (raw here, EMA from the training log), mean
KL(p_t || p_(t-1)) per loop t = 2..10, AUROC of -KL_t and of max confidence for "the loop-t answer is right", the exit
curve (stop at the first t >= 2 with KL_t < epsilon) with its chosen epsilon, and the scoreboard plot. Results go to
results/ first, then are appended to the training run in MLflow (found by tags).

    CUDA_VISIBLE_DEVICES=3 .venv/bin/python tasks/T42_kl_settle_loss/analyse_kl.py --arm a [--limit 512 --no-mlflow]
"""
import argparse
import json
import sys
from pathlib import Path

import torch

TASK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TASK_DIR.parent / "T43_cls_gate"))
import exit_rule as er  # noqa: E402

from src.mlflow_log import append_analysis  # noqa: E402

RESULTS = TASK_DIR / "results"
ARMS = {"a": "T42-a_kl_settle_0.1_30ep.pt", "b": "T42-b_kl_settle_1.0_30ep.pt"}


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


def main() -> None:
    """Collect outputs, analyse, write files, append to MLflow."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = er.load_trained(er.CHECKPOINT_DIR / ARMS[args.arm], device)
    test_idx = list(range(args.limit)) if args.limit else None
    test = er.collect(model, er.eval_loader(model, "validation", args.data_root, args.batch_size, args.num_workers,
                                            test_idx), device)
    heldout = er.collect(model, er.eval_loader(model, "train", args.data_root, args.batch_size, args.num_workers,
                                               er.heldout_indices(args.limit)), device)
    test_correct = er.correct_per_loop(test["logits"], test["labels"])
    heldout_correct = er.correct_per_loop(heldout["logits"], heldout["labels"])
    loop_top1 = er.fixed_depth(test_correct)
    check = er.logged_check(loop_top1[-1], RESULTS / f"unroll_T42-{args.arm}-s0.json") if not args.limit else None
    if check is not None and not check["passed"]:
        raise SystemExit(f"loop-10 top-1 {check['ours']} != logged {check['logged_final_test_acc']}: wrong checkpoint?")

    test_kl, heldout_kl = er.kl_between_loops(test["logits"]), er.kl_between_loops(heldout["logits"])
    kl_mean = {t + 1: float(test_kl[t].mean()) for t in range(1, test_kl.shape[0])}
    auroc_kl, pooled_kl = er.auroc_per_loop(-test_kl, test_correct)
    auroc_conf, pooled_conf = er.auroc_per_loop(er.max_confidence(test["logits"]), test_correct)
    result = er.sweep(heldout_kl, heldout_correct, test_kl, test_correct, first_loop=2)
    chosen = result["chosen"]
    oracle = er.oracle_points(test_correct)

    suffix = f"T42-{args.arm}" + ("_smoke" if args.limit else "")
    RESULTS.mkdir(exist_ok=True)
    board_png = RESULTS / f"scoreboard_{suffix}.png"
    er.scoreboard_plot(board_png, f"T42-{args.arm}: exit when KL between loops < cutoff vs fixed depth",
                       "KL(p_t || p_(t-1))", result, oracle, er.t35_stored_curve())
    summary = {"arm": args.arm, "checkpoint": ARMS[args.arm], "n_test": len(test["labels"]),
               "n_heldout": len(heldout["labels"]), "logged_check": check, "loop_test_acc": loop_top1,
               "kl_mean": kl_mean, "auroc_kl_t": auroc_kl, "auroc_kl_pooled": pooled_kl,
               "auroc_maxconf_t": auroc_conf, "auroc_maxconf_pooled": pooled_conf, "exit": result,
               "oracle_curve": oracle}
    json_path = RESULTS / f"kl_analysis_{suffix}.json"
    json_path.write_text(json.dumps(summary, indent=1))
    print(f"[T42-{args.arm}] loop top-1 {[round(v, 2) for v in loop_top1]}; mean KL "
          f"{[round(v, 4) for v in kl_mean.values()]}; AUROC KL {pooled_kl} vs maxconf {pooled_conf}; chosen eps "
          f"{chosen['tau']:.5f}: test {chosen['test_top1']:.2f}% at {chosen['test_mean_loops']:.2f} loops "
          f"(gain {chosen['test_gain']:+.2f})", flush=True)
    if not args.no_mlflow and not args.limit:
        loop = {t + 1: v for t, v in enumerate(loop_top1)}
        append_analysis("T42", args.arm, {"kl_mean": kl_mean, "loop_test_acc": loop, "auroc_kl_t": auroc_kl,
                                          "auroc_maxconf_t": auroc_conf},
                        {"auroc_kl_pooled": pooled_kl, "auroc_maxconf_pooled": pooled_conf,
                         "exit_epsilon": chosen["tau"], "exit_test_top1": chosen["test_top1"],
                         "exit_mean_loops": chosen["test_mean_loops"], "exit_gain_vs_fixed": chosen["test_gain"]},
                        [board_png, json_path])


if __name__ == "__main__":
    main()
