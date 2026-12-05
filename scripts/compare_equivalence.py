"""Compare two results JSONs for the Session 4 equivalence check (src.train vs src.tune equivalence mode).

Pass rule: history[0] train_loss, test_loss, train_acc, test_acc, lr exactly equal; params and gflops exactly equal;
args equal except the keys tune.py sets on purpose. throughput_img_s and epoch_time_s are ignored. With --tolerance,
|loss| <= 0.01 and |acc| <= 0.8 pt instead of exact equality (only if A vs A is not repeatable on this machine).

    .venv/bin/python scripts/compare_equivalence.py A.json B.json [--tolerance]
"""
import argparse
import json
import sys

HISTORY_KEYS = ("train_loss", "test_loss", "train_acc", "test_acc", "lr")
TOP_KEYS = ("params", "gflops")
ARGS_IGNORED = {"out_dir", "tag", "save_checkpoint", "mlflow", "mlflow_tags", "mlflow_experiment", "mlflow_run_name"}
LOSS_TOL, ACC_TOL = 0.01, 0.8


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--tolerance", action="store_true")
    return parser.parse_args()


def close(key: str, a, b, tolerance: bool) -> bool:
    """Exact equality, or the tolerance for loss / acc keys."""
    if not tolerance or key == "lr":
        return a == b
    return abs(a - b) <= (LOSS_TOL if key.endswith("loss") else ACC_TOL)


def differences(a: dict, b: dict, tolerance: bool = False) -> list[str]:
    """Human-readable list of every field that breaks the pass rule (empty = PASS)."""
    diffs = [f"history[0].{k}: {a['history'][0].get(k)} != {b['history'][0].get(k)}" for k in HISTORY_KEYS
             if not close(k, a["history"][0].get(k), b["history"][0].get(k), tolerance)]
    diffs += [f"{k}: {a.get(k)} != {b.get(k)}" for k in TOP_KEYS if a.get(k) != b.get(k)]
    args_a, args_b = a.get("args", {}), b.get("args", {})
    for key in sorted((set(args_a) | set(args_b)) - ARGS_IGNORED):
        if args_a.get(key) != args_b.get(key):
            diffs.append(f"args.{key}: {args_a.get(key)!r} != {args_b.get(key)!r}")
    return diffs


def main() -> None:
    """Print PASS or the differing fields; exit 1 on failure."""
    options = parse_args()
    with open(options.a) as fa, open(options.b) as fb:
        diffs = differences(json.load(fa), json.load(fb), options.tolerance)
    if diffs:
        print("FAIL\n" + "\n".join(diffs))
        sys.exit(1)
    print("PASS" + (" (tolerance)" if options.tolerance else " (exact)"))


if __name__ == "__main__":
    main()
