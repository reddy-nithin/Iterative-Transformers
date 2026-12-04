"""T44: which pretrained block can stand in for which? Full 12 x 12 block swap grid on the fine-tuned 12-block model.

For every slot j (1..12) and block i (1..12), a copy of block i replaces the block in slot j and the CIFAR-100 test set
is scored once (i = j: the unswapped model). No training, no gradients. Slots and blocks are 1-based here (slot j holds
timm block j - 1). Outputs go to --out-dir first, then the run is logged to MLflow (failures there only warn).

    CUDA_VISIBLE_DEVICES=3 .venv/bin/python tasks/T44_block_swap_grid/swap_grid.py \
        --checkpoint /storage/INSLAB/Data/nrs3qy/checkpoints/itertf/T37-a_baseline_12blk_30ep.pt \
        --out-dir tasks/T44_block_swap_grid/results
"""
import argparse
import copy
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch import nn

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.data import make_loaders  # noqa: E402
from src.models import build  # noqa: E402
from src.train import evaluate, model_kwargs  # noqa: E402

EXPECTED_DIAGONAL = 85.08  # T37-a final test top-1
DIAGONAL_TOLERANCE = 0.05
LOOPED_SLOTS = range(3, 13)  # slots our 2+10 loop replaces (1-based)
EXPERIMENT = "itertf-tasks"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options of the grid script."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True, help="T37 12-block checkpoint (model name + kwargs + weights)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--data-root", default="data")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--subset", type=int, default=0, help="score only N test images (smoke test; skips the 85.08 check)")
    p.add_argument("--no-mlflow", action="store_true", help="skip MLflow logging (smoke test)")
    return p.parse_args(argv)


def load_model(checkpoint_path: str) -> tuple[nn.Module, dict]:
    """The model rebuilt from the stored name and kwargs, weights loaded strictly; plus the raw checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build(checkpoint["model"], pretrained=False, **checkpoint["model_kwargs"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint


def card_kwargs_match(checkpoint: dict) -> bool:
    """Cross-check: the model=12blk card gives the same model name and kwargs as the checkpoint stores."""
    from hydra import compose, initialize_config_dir

    from src.train_h import cfg_to_args
    with initialize_config_dir(config_dir=str(REPO / "conf"), version_base="1.3"):
        args = cfg_to_args(compose("train", overrides=["model=12blk"]))
    return args.model == checkpoint["model"] and model_kwargs(args) == checkpoint["model_kwargs"]


def swapped(model: nn.Module, block: int, slot: int) -> nn.Module:
    """A copy of `model` whose slot `slot` holds a copy of block `block` (both 1-based). `model` is not changed."""
    clone = copy.deepcopy(model)
    clone.blocks[slot - 1] = copy.deepcopy(model.blocks[block - 1])
    return clone


def score_grid(model: nn.Module, loader, device: torch.device) -> list[list[float]]:
    """grid[i-1][j-1] = test top-1 (%) with block i in slot j."""
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    use_amp = device.type == "cuda"
    depth = len(model.blocks)
    unswapped, _ = evaluate(model.to(device), loader, device, use_amp, criterion)  # scored once: the diagonal
    print(f"[T44] unswapped model: {unswapped:.2f}", flush=True)
    grid = [[unswapped if block == slot else 0.0 for slot in range(depth)] for block in range(depth)]
    for slot in range(1, depth + 1):
        for block in range(1, depth + 1):
            if block == slot:
                continue
            started = time.time()
            candidate = swapped(model, block, slot).to(device)
            grid[block - 1][slot - 1], _ = evaluate(candidate, loader, device, use_amp, criterion)
            print(f"[T44] block {block:2d} in slot {slot:2d}: {grid[block - 1][slot - 1]:6.2f} "
                  f"({time.time() - started:.0f}s)", flush=True)
            del candidate
    return grid


def slot_ranking(grid: list[list[float]]) -> list[tuple[int, float]]:
    """(block, mean top-1 over slots 3..12), best first. Uses every pair, the block's own slot included."""
    means = [(block, sum(grid[block - 1][slot - 1] for slot in LOOPED_SLOTS) / len(LOOPED_SLOTS))
             for block in range(1, len(grid) + 1)]
    return sorted(means, key=lambda pair: pair[1], reverse=True)


def write_outputs(out_dir: Path, grid: list[list[float]], ranking: list[tuple[int, float]], meta: dict) -> list[Path]:
    """swap_grid.csv/.md/.json, slot3to12_ranking.csv and swap_heatmap.png; returns their paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    depth = len(grid)
    paths = [out_dir / name for name in ("swap_grid.csv", "swap_grid.md", "swap_grid.json", "slot3to12_ranking.csv",
                                         "swap_heatmap.png")]
    with paths[0].open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["block\\slot", *range(1, depth + 1)])
        writer.writerows([[block, *(f"{v:.2f}" for v in row)] for block, row in enumerate(grid, 1)])
    lines = ["| block \\ slot | " + " | ".join(str(s) for s in range(1, depth + 1)) + " |",
             "|---" * (depth + 1) + "|"]
    lines += [f"| {block} | " + " | ".join(f"{v:.1f}" for v in row) + " |" for block, row in enumerate(grid, 1)]
    paths[1].write_text("\n".join(lines) + "\n")
    paths[2].write_text(json.dumps({**meta, "grid_top1": grid, "slot3to12_ranking": ranking}, indent=2))
    with paths[3].open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rank", "block", "mean_top1_slots3to12"])
        writer.writerows([[rank, block, f"{mean:.2f}"] for rank, (block, mean) in enumerate(ranking, 1)])
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(grid, cmap="viridis", vmin=0, vmax=100, origin="upper")
    ax.set_xticks(range(depth), [str(s) for s in range(1, depth + 1)])
    ax.set_yticks(range(depth), [str(b) for b in range(1, depth + 1)])
    ax.set_xlabel("Slot j (position in the 12-block model whose block was replaced)")
    ax.set_ylabel("Block i (the copy placed in the slot)")
    ax.set_title("Test top-1 (%) on CIFAR-100 with block i in slot j (diagonal = unswapped)")
    for block in range(depth):
        for slot in range(depth):
            ax.text(slot, block, f"{grid[block][slot]:.0f}", ha="center", va="center", fontsize=6,
                    color="white" if grid[block][slot] < 50 else "black")
    fig.colorbar(image, ax=ax, label="Test top-1 (%)")
    fig.tight_layout()
    fig.savefig(paths[4], dpi=150)
    plt.close(fig)
    return paths


def log_to_mlflow(args: argparse.Namespace, grid: list[list[float]], ranking: list[tuple[int, float]],
                  paths: list[Path]) -> None:
    """One MLflow run T44-grid-s0 with the grid numbers and files; any failure only prints a warning."""
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        raise SystemExit("MLFLOW_TRACKING_URI is not set (see ~/.bashrc); rerun with it, or pass --no-mlflow")
    try:
        import mlflow

        from src.mlflow_log import get_or_create_experiment
        mlflow.set_tracking_uri(uri)
        experiment_id = get_or_create_experiment(mlflow, EXPERIMENT)
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        tags = {"task": "T44", "wave": "4", "purpose": "diagnostic", "arm": "grid", "git_commit": commit,
                "launch_command": "python " + " ".join(sys.argv)}
        with mlflow.start_run(experiment_id=experiment_id, run_name="T44-grid-s0", tags=tags):
            mlflow.log_param("checkpoint", args.checkpoint)
            mlflow.log_metric("diag_top1", grid[0][0])
            mlflow.log_metric("best_block_mean_slots3to12", ranking[0][1])
            for block, mean in sorted(ranking):
                mlflow.log_metric("block_mean_slots3to12", mean, step=block)
            for path in paths:
                mlflow.log_artifact(str(path))
    except Exception as error:  # noqa: BLE001 - MLflow must never lose the results already on disk
        print(f"[mlflow] WARNING: logging T44 failed ({type(error).__name__}: {error}); results are in "
              f"{paths[0].parent}", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> None:
    """Rebuild the T37 model, check the cards and the unswapped accuracy, score the grid, save, log."""
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(args.checkpoint)
    if not card_kwargs_match(checkpoint):
        print(f"[T44] WARNING (gotcha): the model=12blk card differs from the checkpoint ({checkpoint['model']}, "
              f"{checkpoint['model_kwargs']}); the checkpoint wins", file=sys.stderr, flush=True)
    _, loader = make_loaders(model, args.data_root, args.batch_size, args.num_workers, args.subset, 0)
    grid = score_grid(model, loader, device)
    diagonal = [grid[k][k] for k in range(len(grid))]
    if not args.subset and abs(diagonal[0] - EXPECTED_DIAGONAL) > DIAGONAL_TOLERANCE:
        raise SystemExit(f"[T44] unswapped top-1 {diagonal[0]:.2f} is not {EXPECTED_DIAGONAL} +- "
                         f"{DIAGONAL_TOLERANCE}: wrong checkpoint or data; stopping (write a gotcha)")
    ranking = slot_ranking(grid)
    meta = {"checkpoint": args.checkpoint, "subset": args.subset, "diag_top1": diagonal[0]}
    paths = write_outputs(Path(args.out_dir), grid, ranking, meta)
    print("[T44] slots 3-12 ranking: " + ", ".join(f"b{b} {m:.2f}" for b, m in ranking), flush=True)
    if not args.no_mlflow:
        log_to_mlflow(args, grid, ranking, paths)


if __name__ == "__main__":
    main()
