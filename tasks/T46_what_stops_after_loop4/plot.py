"""T46 plots from results/cls_change_<model>.json (see the README for the "How to read this" captions).

1. rel_cls_by_model.png      relative CLS change per loop, every model (log y)
2. T31-a_attn_mlp.png        T31-a: size of the attention and MLP parts of the CLS update, and cos(a, m)
3. T31-a_cls_vs_patch.png    T31-a: relative change of CLS vs patch tokens
4. T31-a_groups.png          T31-a: relative CLS change per difficulty group (first loop right)
5. T31-a_flips.png           T31-a: images going wrong->right and right->wrong at each loop
6. T31-a_heatmap.png         T31-a: right/wrong per image per loop (500 random test images)
7. scoreboard_<model>_<signal>.png   epsilon rule vs the best mix of fixed depths (T43 scoreboard)

Run from the repo root:  PYTHONPATH=. .venv/bin/python tasks/T46_what_stops_after_loop4/plot.py [--results DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TASK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TASK_DIR))
from cls_change import GROUPS  # noqa: E402
from exit_rule import scoreboard_plot, t35_stored_curve  # noqa: E402

COLORS = {"T31-a": "C0", "T11-d": "C1", "T36-b": "C2", "T39-f": "C3"}
MAIN = "T31-a"


def series(result: dict, key: str) -> tuple[list[int], list[float]]:
    """(loops, values) for one per-loop key, skipping missing values."""
    rows = [r for r in result["per_loop"] if r[key] is not None]
    return [r["loop"] for r in rows], [r[key] for r in rows]


def save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}", flush=True)


def plot_rel_by_model(results: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, result in results.items():
        x, y = series(result, "rel_cls")
        ax.plot(x, y, "o-", ms=3, color=COLORS.get(name), label=f"{name} ({result['layout']})")
        if result["trained_depth"]:
            ax.axvline(result["trained_depth"], color=COLORS.get(name), ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("Loop t (body block passes)")
    ax.set_ylabel("CLS change this loop, relative\n(|CLS_t - CLS_t-1| / |CLS_t-1|, log scale)")
    ax.set_title("How much CLS still moves at each loop")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    save(fig, out / "rel_cls_by_model.png")


def plot_attn_mlp(result: dict, out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for key, label in (("a_norm", "attention part |a|"), ("m_norm", "MLP part |m|"), ("d_norm", "total update |a+m|")):
        x, y = series(result, key)
        ax1.plot(x, y, "o-", ms=3, label=label)
    ax1.set_yscale("log")
    ax1.set_xlabel("Loop t")
    ax1.set_ylabel("Size of the CLS update (vector length, log scale)")
    ax1.set_title(f"{result['model']}: who moves CLS")
    ax1.grid(alpha=0.3, which="both")
    ax1.legend(fontsize=8)
    x, y = series(result, "cos_am")
    ax2.plot(x, y, "o-", ms=3, color="C4")
    ax2.axhline(0, color="grey", lw=1)
    ax2.set_ylim(-1, 1)
    ax2.set_xlabel("Loop t")
    ax2.set_ylabel("cos(attention part, MLP part)\n(-1 = they cancel, +1 = same direction)")
    ax2.set_title("Do the two parts cancel each other?")
    ax2.grid(alpha=0.3)
    save(fig, out / f"{result['model']}_attn_mlp.png")


def plot_cls_vs_patch(result: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key, label in (("rel_cls", "CLS token"), ("patch_rel", "image patch tokens (mean of 196)"),
                       ("z_step", "normed CLS direction (1 - cos), what the classifier reads")):
        x, y = series(result, key)
        ax.plot(x, y, "o-", ms=3, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("Loop t")
    ax.set_ylabel("Change this loop, relative (log scale)")
    ax.set_title(f"{result['model']}: does CLS stop before the image tokens do?")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    save(fig, out / f"{result['model']}_cls_vs_patch.png")


def plot_groups(result: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, group in enumerate(GROUPS):
        info = result["groups"][group]
        if not info["n"]:
            continue
        y = info["rel_cls_per_loop"]
        label = f"never right (n={info['n']})" if group == "never" else f"first right at loop {group} (n={info['n']})"
        ax.plot(range(1, len(y) + 1), y, "o-", ms=3, color=f"C{i}", label=label)
    ax.set_yscale("log")
    ax.set_xlabel("Loop t")
    ax.set_ylabel("CLS change this loop, relative (log scale)")
    ax.set_title(f"{result['model']}: do hard images keep moving longer?")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    save(fig, out / f"{result['model']}_groups.png")


def plot_flips(result: dict, out: Path) -> None:
    rows = result["per_loop"][1:]
    loops = np.array([r["loop"] for r in rows])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(loops - 0.2, [r["wrong_to_right"] for r in rows], 0.4, color="C2", label="wrong -> right (fixed)")
    ax.bar(loops + 0.2, [r["right_to_wrong"] for r in rows], 0.4, color="C3", label="right -> wrong (broken)")
    ax.set_yscale("log")
    ax.set_xlabel("Loop t (change from loop t-1 to t)")
    ax.set_ylabel(f"Test images (of {result['n_test']}, log scale)")
    ax.set_title(f"{result['model']}: answers fixed vs broken at each loop")
    ax.grid(alpha=0.3, axis="y", which="both")
    ax.legend(fontsize=8)
    save(fig, out / f"{result['model']}_flips.png")


def plot_heatmap(result: dict, out: Path) -> None:
    rows = np.array(result["heatmap"]["rows"])
    fig, ax = plt.subplots(figsize=(6, 7))
    ax.imshow(rows, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1, interpolation="nearest",
              extent=(0.5, rows.shape[1] + 0.5, rows.shape[0], 0))
    ax.set_xlabel("Loop t")
    ax.set_ylabel(f"{rows.shape[0]} random test images, sorted by first loop right\n(never-right at the bottom)")
    ax.set_title(f"{result['model']}: right (green) or wrong (red) at each loop")
    save(fig, out / f"{result['model']}_heatmap.png")


def plot_scoreboards(results: dict, out: Path) -> None:
    t35 = t35_stored_curve()
    for name, result in results.items():
        for signal, swept in result["epsilon_rule"].items():
            scoreboard_plot(out / f"scoreboard_{name}_{signal}.png",
                            f"{name}: stop when CLS change < eps ({signal})", signal, swept, result["oracle_curve"],
                            t35)
            print(f"wrote {out / f'scoreboard_{name}_{signal}.png'}", flush=True)


def log_to_mlflow(results: dict, out: Path) -> None:
    """Attach the PNGs to each model's T46 analysis run (if it was logged). Never fails."""
    import os
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        return
    try:
        import mlflow
        mlflow.set_tracking_uri(uri)
        for name, result in results.items():
            run_id = result.get("mlflow_run_id")
            if not run_id:
                continue
            with mlflow.start_run(run_id=run_id):
                for png in sorted(out.glob("*.png")):
                    if png.name.startswith(name) or png.name.startswith(f"scoreboard_{name}") or \
                            png.name == "rel_cls_by_model.png":
                        mlflow.log_artifact(str(png), artifact_path="plots")
    except Exception as e:  # noqa: BLE001
        print(f"[mlflow] WARNING: plots not attached: {e!r}", file=sys.stderr, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(TASK_DIR / "results"))
    out = Path(parser.parse_args().results)
    results = {p.stem.removeprefix("cls_change_"): json.loads(p.read_text())
               for p in sorted(out.glob("cls_change_*.json"))}
    if not results:
        raise SystemExit(f"no cls_change_*.json in {out}")
    plot_rel_by_model(results, out)
    main_result = results.get(MAIN) or next(iter(results.values()))
    plot_attn_mlp(main_result, out)
    plot_cls_vs_patch(main_result, out)
    plot_groups(main_result, out)
    plot_flips(main_result, out)
    plot_heatmap(main_result, out)
    plot_scoreboards(results, out)
    log_to_mlflow(results, out)


if __name__ == "__main__":
    main()
