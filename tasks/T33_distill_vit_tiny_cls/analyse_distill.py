"""T33 analysis (no training): how close does each distilled student get to the teacher, loop by loop?

Per arm: loads the trained student checkpoint (strict) and the frozen T37 teacher, then on the CIFAR-100 test set
reports per-loop readout top-1 (final raw here, EMA from the training log), the per-loop cosine between the student's
CLS after loop k and the teacher's CLS after layer k + 2 (raw token vectors, the path ladder), and the mean wall time
per training epoch (results JSON). Each arm writes results/distill_analysis_T33-<arm>.json; the plot
results/cls_cos_per_loop.png is redrawn from every arm analysed so far. Values are appended to the training run in
MLflow (found by tags).

    CUDA_VISIBLE_DEVICES=3 .venv/bin/python tasks/T33_distill_vit_tiny_cls/analyse_distill.py --arm a
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

TASK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TASK_DIR.parent / "T43_cls_gate"))
import exit_rule as er  # noqa: E402

from src.distill import load_teacher, student_loop_states, teacher_layer_states  # noqa: E402
from src.mlflow_log import append_analysis  # noqa: E402
from src.per_loop_readout import readout  # noqa: E402

RESULTS = TASK_DIR / "results"
TEACHER = "/storage/INSLAB/Data/nrs3qy/checkpoints/itertf/T37-a_baseline_12blk_30ep.pt"
CARDS = ("final_cls", "final_logits", "path_tf_quarter", "path_tf_half", "path_off_quarter", "path_off_half",
         "path_full_readout")
ARMS = {arm: f"T33-{arm}_{card}_30ep.pt" for arm, card in zip("abcdefg", CARDS)}


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--arm", choices=sorted(ARMS), required=True)
    p.add_argument("--data-root", default="data")
    p.add_argument("--batch-size", type=int, default=250)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="smoke: first N test images, no checks")
    p.add_argument("--no-mlflow", action="store_true")
    return p.parse_args()


@torch.no_grad()
def per_loop_numbers(student, teacher, loader, device) -> tuple[list[float], list[float]]:
    """(top-1 % per loop, mean cosine student CLS loop k vs teacher CLS layer k + 2), over the loader."""
    hits, cos_sum, n = None, None, 0
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            states, head = student_loop_states(student, images)
            targets = teacher_layer_states(teacher, images)[head:]
            batch_hits = torch.stack([(readout(student, s, []).argmax(-1) == labels).sum() for s in states])
        batch_cos = torch.stack([F.cosine_similarity(s[:, 0].float(), t[:, 0].float(), dim=-1).sum()
                                 for s, t in zip(states, targets)])
        hits = batch_hits if hits is None else hits + batch_hits
        cos_sum = batch_cos if cos_sum is None else cos_sum + batch_cos
        n += labels.numel()
    return (100.0 * hits.double() / n).tolist(), (cos_sum.double() / n).tolist()


def cos_plot(path: Path) -> None:
    """One line per analysed arm: cosine with the teacher's matching layer over loops."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for arm in sorted(ARMS):
        file = RESULTS / f"distill_analysis_T33-{arm}.json"
        if file.exists():
            cos = json.loads(file.read_text())["cls_cos_teacher"]
            ax.plot(range(1, len(cos) + 1), cos, "o-", label=f"T33-{arm} ({CARDS['abcdefg'.index(arm)]})")
    ax.set_xlabel("Student loop k (teacher layer k + 2)")
    ax.set_ylabel("Cosine between student CLS and teacher CLS")
    ax.set_title("T33: how close each student's CLS is to the teacher's, loop by loop")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Collect, analyse, write files, append to MLflow."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    student = er.load_trained(er.CHECKPOINT_DIR / ARMS[args.arm], device)
    teacher = load_teacher(TEACHER, device)
    loader = er.eval_loader(student, "validation", args.data_root, args.batch_size, args.num_workers,
                            list(range(args.limit)) if args.limit else None)
    loop_top1, cos = per_loop_numbers(student, teacher, loader, device)
    results_json = RESULTS / f"unroll_T33-{args.arm}-s0.json"
    check = er.logged_check(loop_top1[-1], results_json) if not args.limit else None
    if check is not None and not check["passed"]:
        raise SystemExit(f"loop-10 top-1 {check['ours']} != logged {check['logged_final_test_acc']}: wrong checkpoint?")
    epoch_time = None
    if results_json.exists():
        history = json.loads(results_json.read_text())["history"]
        epoch_time = sum(h["epoch_time_s"] for h in history) / len(history)

    suffix = f"T33-{args.arm}" + ("_smoke" if args.limit else "")
    RESULTS.mkdir(exist_ok=True)
    json_path = RESULTS / f"distill_analysis_{suffix}.json"
    json_path.write_text(json.dumps({"arm": args.arm, "checkpoint": ARMS[args.arm], "logged_check": check,
                                     "loop_test_acc": loop_top1, "cls_cos_teacher": cos,
                                     "mean_epoch_time_s": epoch_time}, indent=1))
    plot = RESULTS / "cls_cos_per_loop.png"
    if not args.limit:
        cos_plot(plot)
    print(f"[T33-{args.arm}] loop top-1 {[round(v, 2) for v in loop_top1]}; CLS cosine with teacher "
          f"{[round(v, 3) for v in cos]}; mean epoch {epoch_time}", flush=True)
    if not args.no_mlflow and not args.limit:
        loops = range(1, len(cos) + 1)
        append_analysis("T33", args.arm, {"loop_test_acc": dict(zip(loops, loop_top1)),
                                          "cls_cos_teacher": dict(zip(loops, cos))},
                        {"mean_epoch_time_s": epoch_time}, [plot, json_path])


if __name__ == "__main__":
    main()
