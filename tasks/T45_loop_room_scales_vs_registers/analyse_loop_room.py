"""T45 analysis (no training): what did the loop do with its loop number (a) or its scratch tokens (b)?

Both arms: per-loop readout top-1 on the CIFAR-100 test set (final top-1 raw here, EMA from the training log).
Arm a: the learned scales s_attn, s_mlp, s_out per loop (mean and std over the 192 channels) and a plot.
Arm b: per loop, the share of CLS's attention on the 4 register keys (summed over the 4 keys, averaged over heads and
test images) and the mean token norm of registers and patches after the loop; plots of both.
Results go to results/ first, then are appended to the training run in MLflow (found by tags).

    CUDA_VISIBLE_DEVICES=3 .venv/bin/python tasks/T45_loop_room_scales_vs_registers/analyse_loop_room.py --arm a
"""
import argparse
import json
import sys
from pathlib import Path

import torch

TASK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TASK_DIR.parent / "T43_cls_gate"))
import exit_rule as er  # noqa: E402

from src.cls_only_loop import cls_query_and_keys_values  # noqa: E402
from src.mlflow_log import append_analysis  # noqa: E402
from src.per_loop_readout import split_loop  # noqa: E402

RESULTS = TASK_DIR / "results"
ARMS = {"a": "T45-a_loop_scales_30ep.pt", "b": "T45-b_registers4_30ep.pt"}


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
def scale_stats(body: torch.nn.Module) -> dict[str, dict[int, float]]:
    """Mean and std over channels of s_attn, s_mlp, s_out at every loop (arm a; no data needed)."""
    stats: dict[str, dict[int, float]] = {f"s_{n}_{s}": {} for n in ("attn", "mlp", "out") for s in ("mean", "std")}
    for t in range(1, body.n_loops + 1):
        for name, scale in zip(("attn", "mlp", "out"), body.scales(t)):
            stats[f"s_{name}_mean"][t] = float(scale.mean())
            stats[f"s_{name}_std"][t] = float(scale.std())
    return stats


class RegisterProbe:
    """Forward hook on the looped block (arm b): per loop, CLS attention on the register keys and token norms."""

    def __init__(self, n_registers: int, n_loops: int):
        self.n_registers, self.n_loops = n_registers, n_loops
        self.calls = 0
        self.attn_sum = torch.zeros(n_loops, dtype=torch.float64)
        self.register_norm_sum = torch.zeros(n_loops, dtype=torch.float64)
        self.patch_norm_sum = torch.zeros(n_loops, dtype=torch.float64)
        self.images = 0

    def __call__(self, block: torch.nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        loop = self.calls % self.n_loops
        self.calls += 1
        x = inputs[0].float()
        attn = block.attn
        q, k, _ = cls_query_and_keys_values(attn, block.norm1(x))
        weights = ((q * attn.scale) @ k.transpose(-2, -1)).softmax(dim=-1)  # (B, heads, 1, N)
        on_registers = weights[..., -self.n_registers:].sum(-1).mean(1).squeeze(-1)  # (B,)
        out = output.float()
        self.attn_sum[loop] += float(on_registers.sum())
        self.register_norm_sum[loop] += float(out[:, -self.n_registers:].norm(dim=-1).mean(-1).sum())
        self.patch_norm_sum[loop] += float(out[:, 1:-self.n_registers].norm(dim=-1).mean(-1).sum())
        if loop == 0:
            self.images += x.shape[0]

    def stats(self) -> dict[str, dict[int, float]]:
        """Per-loop means over images."""
        loops = range(1, self.n_loops + 1)
        return {name: dict(zip(loops, (total / self.images).tolist())) for name, total in
                (("cls_to_registers_attn", self.attn_sum), ("register_norm_mean", self.register_norm_sum),
                 ("patch_norm_mean", self.patch_norm_sum))}


def line_plot(path: Path, title: str, ylabel: str, series: dict[str, dict[int, float]]) -> None:
    """One line per series over loops."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for label, values in series.items():
        ax.plot(sorted(values), [values[t] for t in sorted(values)], "o-", label=label)
    ax.set_xlabel("Loop t (application of the looped block)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Collect, analyse, write files, append to MLflow."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = er.load_trained(er.CHECKPOINT_DIR / ARMS[args.arm], device)
    _, body, _, n_loops = split_loop(model)
    probe, handle = None, None
    if args.arm == "b":
        probe = RegisterProbe(model.patch_drop.registers.shape[1], n_loops)
        handle = body.register_forward_hook(probe)
    loader = er.eval_loader(model, "validation", args.data_root, args.batch_size, args.num_workers,
                            list(range(args.limit)) if args.limit else None)
    test = er.collect(model, loader, device)
    if handle is not None:
        handle.remove()
    loop_top1 = er.fixed_depth(er.correct_per_loop(test["logits"], test["labels"]))
    check = er.logged_check(loop_top1[-1], RESULTS / f"unroll_T45-{args.arm}-s0.json") if not args.limit else None
    if check is not None and not check["passed"]:
        raise SystemExit(f"loop-10 top-1 {check['ours']} != logged {check['logged_final_test_acc']}: wrong checkpoint?")

    suffix = f"T45-{args.arm}" + ("_smoke" if args.limit else "")
    RESULTS.mkdir(exist_ok=True)
    plots = []
    if args.arm == "a":
        stats = scale_stats(body)
        plots.append(RESULTS / f"scales_{suffix}.png")
        line_plot(plots[-1], "T45-a: learned per-loop scales (mean over 192 channels)", "Scale (1 = no change)",
                  {f"s_{n}": stats[f"s_{n}_mean"] for n in ("attn", "mlp", "out")})
    else:
        stats = probe.stats()
        plots.append(RESULTS / f"register_attention_{suffix}.png")
        line_plot(plots[-1], "T45-b: CLS attention on the 4 registers", "Share of CLS attention on registers",
                  {"CLS -> registers": stats["cls_to_registers_attn"]})
        plots.append(RESULTS / f"token_norms_{suffix}.png")
        line_plot(plots[-1], "T45-b: token length after each loop", "Mean token norm (vector length)",
                  {"registers": stats["register_norm_mean"], "patches": stats["patch_norm_mean"]})
    summary = {"arm": args.arm, "checkpoint": ARMS[args.arm], "n_test": len(test["labels"]), "logged_check": check,
               "loop_test_acc": loop_top1, **stats}
    json_path = RESULTS / f"loop_room_analysis_{suffix}.json"
    json_path.write_text(json.dumps(summary, indent=1))
    print(f"[T45-{args.arm}] loop top-1 {[round(v, 2) for v in loop_top1]}; " + "; ".join(
        f"{k} {[round(v, 3) for v in d.values()]}" for k, d in stats.items() if k.endswith(("mean", "attn"))),
          flush=True)
    if not args.no_mlflow and not args.limit:
        append_analysis("T45", args.arm, {**stats, "loop_test_acc": {t + 1: v for t, v in enumerate(loop_top1)}}, {},
                        [*plots, json_path])


if __name__ == "__main__":
    main()
