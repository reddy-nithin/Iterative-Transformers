"""T46: what stops changing after loop 4? Per-loop CLS change and per-image right/wrong (no training).

For each model, the looped body block is run step by step for L loops on the CIFAR-100 test set (and on T43's 5,000
held-out train images, used only to pick the epsilon cutoff). Per loop t and per image it records:
  CLS update d_t = x_t[:, 0] - x_(t-1)[:, 0]: |d_t|, rel_cls = |d_t| / |x_(t-1)[:, 0]|, cos(d_t, d_(t-1));
  the attention / MLP split d_t = a_t + m_t (T19 split_cls_update): |a_t|, |m_t|, cos(a_t, m_t);
  z_step = 1 - cos(z_t, z_(t-1)) with z_t = final_norm(x_t)[:, 0] (what the classifier reads);
  patch_rel = mean over patches of |delta patch| / |patch|; KL(p_t || p_(t-1)); the prediction and right/wrong.
Then: per-loop table, Q1 (what has stopped by loop 5), difficulty groups, Q2 (do hard images keep working),
and Q3 (Dr. Uddin's epsilon rule, plain and EMA, cutoff picked on held-out images, scored on test against the best
mix of fixed depths).

Run from the repo root:
    PYTHONPATH=. .venv/bin/python tasks/T46_what_stops_after_loop4/cls_change.py [--models T31-a ...] [--limit N]
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

TASK_DIR = Path(__file__).resolve().parent
REPO = TASK_DIR.parents[1]
TASKS = REPO / "tasks"
for path in (REPO, TASKS / "T43_cls_gate", TASKS / "T19_cls_update_decomposition"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from exit_rule import (  # noqa: E402  (T43; also puts T35 / T5 / T13 on the path)
    WIN_BAR,
    eval_loader,
    heldout_indices,
    load_trained,
    oracle_points,
    sweep,
)
from decompose import check_plain_block, split_cls_update  # noqa: E402  (T19)
from halting import first_correct_loop  # noqa: E402  (T35)

from src.per_loop_readout import embed, split_loop  # noqa: E402

OLD_CKPT_DIR = Path("/storage/INSLAB/Data/nrs3qy/checkpoints/itertf")
OUTPUTS_DIR = Path("/storage/INSLAB/Data/nrs3qy/itertf-runs/checkpoints")
DEPTH_SWEEP_JSON = TASKS / "T31_random_loop_training" / "results" / "depth_sweep.json"

# name -> checkpoint, loops evaluated, trained depth, where the logged accuracy comes from
MODELS = {
    "T31-a": {"checkpoint": "T31-a_random_loops.pt", "loops": 20, "trained_depth": None, "layout": "2+1* (random)",
              "logged": {"depth_sweep": "T31-a"}},
    "T11-d": {"checkpoint": "T11-d_unroll_n3_30ep.pt", "loops": 20, "trained_depth": 10, "layout": "2+10",
              "logged": {"depth_sweep": "T11-d"}},
    "T36-b": {"checkpoint": "T36-b_2p4_30ep.pt", "loops": 12, "trained_depth": 4, "layout": "2+4",
              "logged": {"results_json": "T36_truncation_controls/results/unroll_T36-b.json"}},
    "T39-f": {"checkpoint": "T39-f_3p4_30ep.pt", "loops": 12, "trained_depth": 4, "layout": "3+4",
              "logged": {"results_json": "T39_p_vs_t_sweep/results/unroll_T39-f.json"}},
}

PER_IMAGE_KEYS = ("rel_cls", "d_norm", "a_norm", "m_norm", "cos_am", "cos_d", "z_step", "patch_rel", "kl")
Q1_KEYS = ("rel_cls", "d_norm", "a_norm", "m_norm", "patch_rel", "z_step", "flip_share", "kl")
Q1_EARLY, Q1_LATE, Q1_STOPPED = 2, 5, 0.10  # "stopped" = value at loop 5 under 10% of the value at loop 2
Q2_STATUS_LOOP, Q2_WINDOW, Q2_END_LOOP, Q2_RATIO = 4, (6, 10), 10, 2.0
EMA_BETA = 0.5
FIRST_EXIT_LOOP = 2
SPLIT_TOLERANCE = 1e-4
SANITY_TOLERANCE, AMP_NOTE_TOLERANCE = 0.05, 0.15  # points
HEATMAP_IMAGES = 500
EPS = 1e-12


# ---------- collection ----------

@torch.no_grad()
def collect(model: nn.Module, loader, device: torch.device, n_loops: int) -> dict:
    """Per-image, per-loop tensors (L, N) for PER_IMAGE_KEYS, predictions (L, N), fp16 logits (L, N, classes),
    labels (N,) and the largest |a + m - d| seen (the split check)."""
    head, body, tail, _ = split_loop(model)
    if tail or hasattr(body, "reset"):
        raise ValueError("T46 needs a plain h+r model (no tail, no stateful body)")
    check_plain_block(body)
    store: dict[str, list] = {key: [] for key in (*PER_IMAGE_KEYS, "preds", "logits")}
    labels, split_err = [], 0.0
    for images, targets in loader:
        x = embed(model, images.to(device, non_blocking=True))
        for block in head:
            x = block(x)
        rows: dict[str, list] = {key: [] for key in store}
        z_prev, d_prev, logp_prev = model.norm(x)[:, 0], None, None
        for _ in range(n_loops):
            parts = split_cls_update(body, x)
            x_new = body(x)
            d = x_new[:, 0] - x[:, 0]
            split_err = max(split_err, float((parts["a"] + parts["m"] - d).abs().max()))
            normed = model.norm(x_new)
            logits = model.forward_head(normed).float()
            logp = F.log_softmax(logits, dim=-1)
            nan = torch.full((x.shape[0],), math.nan, device=x.device)
            rows["d_norm"].append(d.norm(dim=-1))
            rows["rel_cls"].append(d.norm(dim=-1) / x[:, 0].norm(dim=-1).clamp_min(EPS))
            rows["a_norm"].append(parts["a"].norm(dim=-1))
            rows["m_norm"].append(parts["m"].norm(dim=-1))
            rows["cos_am"].append(F.cosine_similarity(parts["a"], parts["m"], dim=-1))
            rows["cos_d"].append(nan if d_prev is None else F.cosine_similarity(d, d_prev, dim=-1))
            rows["z_step"].append(1.0 - F.cosine_similarity(normed[:, 0], z_prev, dim=-1))
            patch_change = (x_new[:, 1:] - x[:, 1:]).norm(dim=-1) / x[:, 1:].norm(dim=-1).clamp_min(EPS)
            rows["patch_rel"].append(patch_change.mean(dim=1))
            rows["kl"].append(nan if logp_prev is None else (logp.exp() * (logp - logp_prev)).sum(dim=-1))
            rows["preds"].append(logits.argmax(dim=-1))
            rows["logits"].append(logits.half())
            x, z_prev, d_prev, logp_prev = x_new, normed[:, 0], d, logp
        for key, values in rows.items():
            stacked = torch.stack(values).cpu()
            store[key].append(stacked if key in ("preds", "logits") else stacked.float())
        labels.append(targets)
    out = {key: torch.cat(values, dim=1) for key, values in store.items()}
    out["labels"] = torch.cat(labels)
    out["split_err_max"] = split_err
    return out


# ---------- pure analysis on the collected tensors ----------

def correct_matrix(preds: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """(L, N) bool: is the loop-t prediction right."""
    return preds == labels.unsqueeze(0)


def nanmean(values: torch.Tensor) -> float | None:
    """Mean ignoring NaN; None if every value is NaN."""
    finite = values[~torch.isnan(values)]
    return None if finite.numel() == 0 else float(finite.double().mean())


def transitions(correct: torch.Tensor) -> tuple[list[int], list[int]]:
    """Per loop t = 1..L: number of images going wrong->right and right->wrong from t-1 to t (0 at loop 1)."""
    w2r, r2w = [0], [0]
    for t in range(1, correct.shape[0]):
        w2r.append(int((~correct[t - 1] & correct[t]).sum()))
        r2w.append(int((correct[t - 1] & ~correct[t]).sum()))
    return w2r, r2w


def flip_share(preds: torch.Tensor) -> list[float | None]:
    """Per loop t: % of images whose predicted class differs from loop t-1 (None at loop 1)."""
    return [None] + [100.0 * float((preds[t] != preds[t - 1]).float().mean()) for t in range(1, preds.shape[0])]


def per_loop_table(out: dict) -> list[dict]:
    """One row per loop: top-1, the mean of every per-image quantity, flip share and the two transition counts."""
    correct = correct_matrix(out["preds"], out["labels"])
    w2r, r2w = transitions(correct)
    flips = flip_share(out["preds"])
    rows = []
    for t in range(correct.shape[0]):
        row = {"loop": t + 1, "top1": round(100.0 * float(correct[t].float().mean()), 2)}
        for key in PER_IMAGE_KEYS:
            value = nanmean(out[key][t])
            row[key] = None if value is None else round(value, 6)
        row["flip_share"] = None if flips[t] is None else round(flips[t], 3)
        row["wrong_to_right"], row["right_to_wrong"] = w2r[t], r2w[t]
        rows.append(row)
    return rows


def q1_stopped(table: list[dict], keys=Q1_KEYS, early: int = Q1_EARLY, late: int = Q1_LATE,
               threshold: float = Q1_STOPPED) -> dict:
    """For each quantity: value at loop `late` / value at loop `early`, and stopped = ratio < threshold."""
    rows = {row["loop"]: row for row in table}
    result = {}
    for key in keys:
        first, last = rows[early][key], rows[late][key]
        ratio = None if first in (None, 0) or last is None else last / first
        result[key] = {f"loop{early}": first, f"loop{late}": last,
                       "ratio": None if ratio is None else round(ratio, 4),
                       "stopped": None if ratio is None else bool(ratio < threshold)}
    stopped = [k for k, v in result.items() if v["stopped"]]
    moving = [k for k, v in result.items() if v["stopped"] is False]
    answer = (f"After loop 4, {', '.join(stopped) or 'nothing'} stop changing (under 10% of their loop-2 size); "
              f"{', '.join(moving) or 'nothing'} keep changing.")
    return {"quantities": result, "stopped": stopped, "still_moving": moving, "answer": answer}


def group_label(e: int, never: int = 0) -> str:
    """Difficulty group of an image from e = first loop it is right (0 = never)."""
    if e == never:
        return "never"
    return str(e) if e <= 4 else "5+"


GROUPS = ("1", "2", "3", "4", "5+", "never")


def difficulty_groups(out: dict) -> dict:
    """Per group (by first loop right): image count, mean rel_cls per loop, and transitions after loop 4."""
    correct = correct_matrix(out["preds"], out["labels"])
    e = first_correct_loop(correct)
    labels = [group_label(int(v)) for v in e]
    result = {}
    for group in GROUPS:
        mask = torch.tensor([label == group for label in labels])
        if not bool(mask.any()):
            result[group] = {"n": 0}
            continue
        sub = correct[:, mask]
        w2r, r2w = transitions(sub)
        result[group] = {
            "n": int(mask.sum()),
            "rel_cls_per_loop": [round(nanmean(out["rel_cls"][t, mask]), 6) for t in range(correct.shape[0])],
            "wrong_to_right_after_4": int(sum(w2r[Q2_STATUS_LOOP:])),
            "right_to_wrong_after_4": int(sum(r2w[Q2_STATUS_LOOP:])),
        }
    return result


def q2_hard_images(out: dict) -> dict:
    """Do images that are still wrong at loop 4 keep working, and does it pay? Hard = wrong at loop 4,
    easy = right at loop 4 (status at loop 4, so the groups do not use later correctness)."""
    correct = correct_matrix(out["preds"], out["labels"])
    n_loops = correct.shape[0]
    end = min(Q2_END_LOOP, n_loops)
    lo, hi = Q2_WINDOW[0] - 1, min(Q2_WINDOW[1], n_loops)
    hard, easy = ~correct[Q2_STATUS_LOOP - 1], correct[Q2_STATUS_LOOP - 1]
    rel_hard = nanmean(out["rel_cls"][lo:hi][:, hard])
    rel_easy = nanmean(out["rel_cls"][lo:hi][:, easy])
    ratio = None if not rel_easy else rel_hard / rel_easy
    fixed = int((correct[end - 1] & hard).sum())
    broken = int((~correct[end - 1] & easy).sum())
    keeps_moving = ratio is not None and ratio >= Q2_RATIO
    pays = fixed > broken
    verdict = "yes" if keeps_moving and pays else ("no" if not keeps_moving and not pays else "mixed")
    return {"n_hard": int(hard.sum()), "n_easy": int(easy.sum()),
            "rel_cls_loops_6_10_hard": None if rel_hard is None else round(rel_hard, 6),
            "rel_cls_loops_6_10_easy": None if rel_easy is None else round(rel_easy, 6),
            "ratio_hard_over_easy": None if ratio is None else round(ratio, 3),
            f"hard_right_at_loop{end}": fixed, f"easy_wrong_at_loop{end}": broken,
            "net_gain_points": round(100.0 * (fixed - broken) / correct.shape[1], 2), "verdict": verdict}


def ema(signal: torch.Tensor, beta: float = EMA_BETA) -> torch.Tensor:
    """Exponential moving average over loops: s_1 = x_1, s_t = beta * s_(t-1) + (1 - beta) * x_t."""
    out = signal.clone()
    for t in range(1, signal.shape[0]):
        out[t] = beta * out[t - 1] + (1.0 - beta) * signal[t]
    return out


def epsilon_rule(heldout: dict, test: dict) -> dict:
    """Dr. Uddin's rule: stop at the first loop t >= 2 with rel_cls_t < eps (plain and EMA). Cutoff picked on the
    held-out images; scored on test against the best mix of fixed depths (T43 sweep)."""
    held_correct = correct_matrix(heldout["preds"], heldout["labels"])
    test_correct = correct_matrix(test["preds"], test["labels"])
    result = {}
    for name, transform in (("rel_cls", lambda s: s), ("rel_cls_ema", ema)):
        swept = sweep(transform(heldout["rel_cls"]), held_correct, transform(test["rel_cls"]), test_correct,
                      FIRST_EXIT_LOOP)
        chosen = swept["chosen"]
        swept["verdict"] = ("worth a trained version" if chosen["test_gain"] > WIN_BAR else "no effect")
        result[name] = swept
    return result


def heatmap_rows(correct: torch.Tensor, n_images: int = HEATMAP_IMAGES, seed: int = 0) -> dict:
    """A random sample of images (rows) x loops, 1 = right, sorted by first loop right (never-right last)."""
    n_total = correct.shape[1]
    picked = np.random.default_rng(seed).choice(n_total, size=min(n_images, n_total), replace=False)
    sub = correct[:, torch.as_tensor(picked)]
    e = first_correct_loop(sub)
    order = sorted(range(sub.shape[1]), key=lambda i: (int(e[i]) == 0, int(e[i])))
    return {"image_index": [int(picked[i]) for i in order],
            "rows": [[int(v) for v in sub[:, i]] for i in order]}


# ---------- sanity ----------

def sanity_check(name: str, table: list[dict]) -> dict:
    """Our per-loop top-1 against the logged numbers (see MODELS)."""
    spec = MODELS[name]
    top1 = [row["top1"] for row in table]
    if "depth_sweep" in spec["logged"]:
        logged = json.loads(DEPTH_SWEEP_JSON.read_text())[spec["logged"]["depth_sweep"]]["acc_per_loops"][:len(top1)]
        diffs = [round(abs(a - b), 3) for a, b in zip(top1, logged)]
    else:
        logged = [json.loads((TASKS / spec["logged"]["results_json"]).read_text())["final_test_acc"]]
        diffs = [round(abs(top1[spec["trained_depth"] - 1] - logged[0]), 3)]
    worst = max(diffs)
    status = ("passed" if worst <= SANITY_TOLERANCE + 1e-9 else
              "passed_with_note" if "results_json" in spec["logged"] and worst <= AMP_NOTE_TOLERANCE else "FAILED")
    return {"logged": logged, "abs_diff": diffs, "max_abs_diff": worst, "status": status}


# ---------- driver ----------

def git_commit() -> str:
    """Current commit hash (short)."""
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                          cwd=REPO).stdout.strip()


def log_mlflow(name: str, result: dict, json_path: Path) -> str | None:
    """One analysis run per model in itertf-tasks (task=T46, wave=5, purpose=analysis). Never fails the task."""
    import os
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        print("[mlflow] WARNING: MLFLOW_TRACKING_URI is not set; not logged", file=sys.stderr, flush=True)
        return None
    try:
        import mlflow
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("itertf-tasks")
        with mlflow.start_run(run_name=f"T46-{name}") as run:
            mlflow.set_tags({"task": "T46", "wave": "5", "purpose": "analysis", "arm": name,
                             "layout": MODELS[name]["layout"], "git_commit": result["commit"]})
            mlflow.log_params({"model": name, "loops": result["loops"], "checkpoint": result["checkpoint"]})
            for row in result["per_loop"]:
                metrics = {k: row[k] for k in ("top1", "rel_cls", "patch_rel", "flip_share", "cos_am") if
                           row[k] is not None}
                mlflow.log_metrics(metrics, step=row["loop"])
            singles = {f"q3_{k}_test_gain": v["chosen"]["test_gain"] for k, v in result["epsilon_rule"].items()}
            ratio = result["q2"]["ratio_hard_over_easy"]
            if ratio is not None:
                singles["q2_ratio_hard_over_easy"] = ratio
            mlflow.log_metrics(singles)
            mlflow.log_artifact(str(json_path), artifact_path="analysis")
            return run.info.run_id
    except Exception as e:  # noqa: BLE001 - results are on disk already; MLflow is a copy
        print(f"[mlflow] WARNING: T46-{name} not logged: {e!r}", file=sys.stderr, flush=True)
        return None


def analyse_model(name: str, args: argparse.Namespace, device: torch.device) -> dict:
    """Collect test + held-out outputs for one model, store them, run the analysis, write the JSON."""
    spec = MODELS[name]
    checkpoint = OLD_CKPT_DIR / spec["checkpoint"]
    model = load_trained(checkpoint, device).float()
    loops = spec["loops"]
    test_idx = list(range(args.limit)) if args.limit else None
    test_loader = eval_loader(model, "validation", args.data_root, args.batch_size, args.num_workers, test_idx)
    held_loader = eval_loader(model, "train", args.data_root, args.batch_size, args.num_workers,
                              heldout_indices(args.limit))
    test = collect(model, test_loader, device, loops)
    heldout = collect(model, held_loader, device, loops)
    outputs_path = Path(args.outputs_dir) / f"T46_{name}_per_loop{'_smoke' if args.limit else ''}.pt"
    outputs_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"test": test, "heldout": heldout}, outputs_path)

    table = per_loop_table(test)
    correct = correct_matrix(test["preds"], test["labels"])
    split_err = max(test["split_err_max"], heldout["split_err_max"])
    result = {
        "model": name, "layout": spec["layout"], "checkpoint": str(checkpoint), "loops": loops,
        "trained_depth": spec["trained_depth"], "n_test": len(test["labels"]), "n_heldout": len(heldout["labels"]),
        "commit": git_commit(), "outputs_file": str(outputs_path),
        "split_check": {"max_abs_err": split_err, "passed": split_err <= SPLIT_TOLERANCE},
        "sanity": None if args.limit else sanity_check(name, table),
        "per_loop": table,
        "q1": q1_stopped(table),
        "groups": difficulty_groups(test),
        "q2": q2_hard_images(test),
        "epsilon_rule": epsilon_rule(heldout, test),
        "oracle_curve": oracle_points(correct),
        "heatmap": heatmap_rows(correct),
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"cls_change_{name}.json"
    json_path.write_text(json.dumps(result, indent=1))
    failed = [k for k, ok in (("split", result["split_check"]["passed"]),
                              ("sanity", result["sanity"] is None or result["sanity"]["status"] != "FAILED")) if not ok]
    if failed:
        raise RuntimeError(f"{name}: sanity gate(s) failed: {failed}; see {json_path}")
    if args.mlflow:
        result["mlflow_run_id"] = log_mlflow(name, result, json_path)
        json_path.write_text(json.dumps(result, indent=1))
    return result


def print_summary(result: dict) -> None:
    """The lines a person reads in the log."""
    name = result["model"]
    print(f"[{name}] top-1 per loop: {[row['top1'] for row in result['per_loop']]}", flush=True)
    print(f"[{name}] rel CLS change per loop: {[row['rel_cls'] for row in result['per_loop']]}", flush=True)
    if result["sanity"]:
        print(f"[{name}] sanity: {result['sanity']['status']} (max diff {result['sanity']['max_abs_diff']})")
    print(f"[{name}] split check max |a+m-d| = {result['split_check']['max_abs_err']:.2e}")
    print(f"[{name}] Q1: {result['q1']['answer']}")
    print(f"[{name}] Q2: {result['q2']['verdict']} {result['q2']}")
    for key, value in result["epsilon_rule"].items():
        chosen = value["chosen"]
        print(f"[{name}] Q3 {key}: {chosen['test_top1']:.2f}% at {chosen['test_mean_loops']:.2f} loops, "
              f"gain {chosen['test_gain']:+.2f} -> {value['verdict']}", flush=True)


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="first N test / held-out images (smoke; no sanity)")
    parser.add_argument("--out-dir", default=str(TASK_DIR / "results"))
    parser.add_argument("--outputs-dir", default=str(OUTPUTS_DIR))
    parser.add_argument("--mlflow", action="store_true", help="log one analysis run per model")
    return parser.parse_args()


def main() -> None:
    """Analyse every requested model in turn."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name in args.models:
        print(f"[run] {name}: {MODELS[name]['layout']}, {MODELS[name]['loops']} loops", flush=True)
        print_summary(analyse_model(name, args, device))


if __name__ == "__main__":
    main()
