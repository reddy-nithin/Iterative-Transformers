"""End-of-study report for src.tune (tune.mode=report): trials.csv, plots, edge flags, zombie list, checkpoint
clean-up and a RESULTS.md skeleton, then the files go to the study's MLflow parent run, which is set FINISHED.

Every number in a report is a VAL accuracy (5k images carved from the CIFAR-100 TRAIN set, models trained on 45k).
"""
import math
from pathlib import Path

import optuna
from omegaconf import DictConfig, OmegaConf
from optuna.trial import TrialState

PLOTS = {"history.png": "plot_optimization_history", "importances.png": "plot_param_importances",
         "slice.png": "plot_slice", "intermediate.png": "plot_intermediate_values"}
OBJECTIVE_LABEL = "Best val accuracy so far (%)"
EDGE_LOW, EDGE_HIGH = 0.10, 0.90
VAL_ONLY_WARNING = ("**VAL-ONLY: every number below is a val accuracy (5k images carved from the CIFAR-100 TRAIN set; "
                    "models trained on the other 45k). Never compare it with, or put it in one table with, a test "
                    "number such as 73.79 or 85.08. Winners are retrained on 50k with 3 seeds and tested once.**")
CAPTIONS = {
    "history.png": "*Axes:* x = trial number (order run); y = best val accuracy so far in that trial. *Marks:* one dot "
                   "per finished trial; the line is the best value found up to that trial. *What to look for:* the "
                   "line should climb early and flatten; a line still climbing at the end means the budget was too "
                   "small.",
    "importances.png": "*Axes:* bars = how much of the score's spread each knob explains (fANOVA importance, 0 to 1). "
                       "*Marks:* one bar per tuned knob. *What to look for:* one dominant bar says that knob matters "
                       "most. Rough under ~30 trials.",
    "slice.png": "*Axes:* x = the value tried for one knob (log scale for lr and weight decay); y = the trial's best "
                 "val accuracy. *Marks:* one dot per trial, colour = trial number. *What to look for:* a peak inside "
                 "the range is good; the best dots piled at an edge mean the range should be widened.",
    "intermediate.png": "*Axes:* x = epoch; y = best val accuracy so far. *Marks:* one line per trial; short lines "
                        "are pruned trials. *What to look for:* pruned lines should sit below the survivors at the "
                        "epoch they stopped.",
}


def edge_position(value: float, low: float, high: float) -> float:
    """Where a log-scale value sits in [low, high]: 0 = at low, 1 = at high."""
    return (math.log(value) - math.log(low)) / (math.log(high) - math.log(low))


def edge_flags(params: dict, space: dict) -> list[str]:
    """Knobs of one trial that sit at the edge of the search range."""
    flags = []
    for knob in ("lr", "weight_decay"):
        if knob in params:
            pos = edge_position(float(params[knob]), float(space[knob]["low"]), float(space[knob]["high"]))
            if pos < EDGE_LOW:
                flags.append(f"{knob}={params[knob]:.3g} near the LOW edge ({pos:.2f} of the log range)")
            elif pos > EDGE_HIGH:
                flags.append(f"{knob}={params[knob]:.3g} near the HIGH edge ({pos:.2f} of the log range)")
    warmup = params.get("warmup_epochs")
    if warmup is not None and warmup in (int(space["warmup_epochs"]["low"]), int(space["warmup_epochs"]["high"])):
        note = " (0 is a hard floor; the range can't be widened below it)" if int(warmup) == 0 else ""
        flags.append(f"warmup_epochs={warmup} at the edge of the range{note}")
    return flags


def save_plots(study: optuna.Study, out_dir: Path) -> dict[str, str]:
    """The four Optuna plots as PNGs; returns {file: reason} for each plot that could not be made."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import optuna.visualization.matplotlib as ovm

    skipped = {}
    for file, function in PLOTS.items():
        try:
            ax = getattr(ovm, function)(study)
            axes = ax if hasattr(ax, "__len__") else [ax]
            for one in getattr(axes, "flat", axes):
                if function != "plot_param_importances" and one.get_ylabel() in ("Objective Value", "Intermediate Value"):
                    one.set_ylabel(OBJECTIVE_LABEL)
            plt.savefig(out_dir / file, dpi=150, bbox_inches="tight")
        except (ValueError, RuntimeError, ZeroDivisionError, IndexError) as error:
            skipped[file] = f"{type(error).__name__}: {error}"
        finally:
            plt.close("all")
    return skipped


def zombie_trials(study: optuna.Study) -> list[int]:
    """Trials still RUNNING (a killed worker leaves them)."""
    return [t.number for t in study.trials if t.state == TrialState.RUNNING]


def best_complete(study: optuna.Study):
    """The best COMPLETE trial, or None."""
    complete = [t for t in study.trials if t.state == TrialState.COMPLETE]
    return max(complete, key=lambda t: t.value) if complete else None


def clean_checkpoints(checkpoint_dir: Path, keep: str | None) -> list[str]:
    """Delete every trial checkpoint of the study except `keep`; returns the deleted paths."""
    deleted = []
    if checkpoint_dir.exists():
        for path in sorted(checkpoint_dir.glob("trial_*.pt")):
            if keep is None or path.resolve() != Path(keep).resolve():
                path.unlink()
                deleted.append(str(path))
    return deleted


def trial_row(trial) -> str:
    """One markdown table row for a COMPLETE trial."""
    attrs, params = trial.user_attrs, trial.params
    return (f"| {trial.number} | {params.get('lr', float('nan')):.3g} | {params.get('weight_decay', float('nan')):.3g} "
            f"| {params.get('warmup_epochs')} | {attrs.get('best_val_acc', trial.value):.2f} | "
            f"{attrs.get('final_val_acc', float('nan')):.2f} | {attrs.get('best_epoch')} | "
            f"{attrs.get('mlflow_run_id')} |")


def results_markdown(cfg: DictConfig, study: optuna.Study, skipped: dict, zombies: list[int]) -> str:
    """The RESULTS.md skeleton: what the code knows, [TODO Nithin] for judgement."""
    attrs = study.user_attrs
    counts = {state.name.lower(): sum(t.state == state for t in study.trials)
              for state in (TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL, TrialState.RUNNING)}
    space = OmegaConf.to_container(cfg.tune.search)
    complete = sorted((t for t in study.trials if t.state == TrialState.COMPLETE), key=lambda t: -t.value)
    header = "| Trial | lr | weight decay | warmup | best val acc | final val acc | best epoch | MLflow child run |\n" \
             "|---|---|---|---|---|---|---|---|"
    lines = [f"# {study.study_name} · recipe check", "", "Question: [TODO Nithin]", "", VAL_ONLY_WARNING, "",
             "## Setup",
             f"- Model card: {attrs.get('model_card')} (layout / P / T in the MLflow parent tags)",
             f"- Search space: {space}",
             f"- Pruner: PatientPruner(MedianPruner(n_startup_trials={cfg.tune.study.pruner.n_startup_trials}, "
             f"n_warmup_steps={cfg.tune.study.pruner.n_warmup_steps}), patience={cfg.tune.study.pruner.patience}); "
             "sampler TPE (multivariate, 5 random starts)",
             f"- Budget: {counts} ; epochs per trial: {attrs.get('epochs', cfg.epochs)} ; "
             f"subset: {attrs.get('subset', cfg.subset)} (0 = full 45k / 5k)",
             f"- Git commit: {attrs.get('git_commit')} ; versions: {attrs.get('versions')}",
             f"- Val split SHA-256: {attrs.get('split_sha256')}",
             "- Canary: [TODO Nithin: canary result for this study, if run]", "",
             "## Best trial", header]
    lines += [trial_row(complete[0])] if complete else ["| (no COMPLETE trial) |||||||"]
    lines += ["", "## Top 5", header] + [trial_row(t) for t in complete[:5]] + ["", "## Edge-of-range flags"]
    best_flags = edge_flags(complete[0].params, space) if complete else []
    for trial in complete[:3]:
        flags = edge_flags(trial.params, space)
        lines.append(f"- trial {trial.number}: {'; '.join(flags) if flags else 'none'}")
    if best_flags:
        lines.append("- **Winner at the edge of the search range: widen the range and rerun before believing it.**")
    if zombies:
        lines += ["", f"## Zombie trials (still RUNNING): {zombies}",
                  "Mark one failed (Python, from ~/itertf): `study.tell(<n>, state=optuna.trial.TrialState.FAIL)`"]
    lines += ["", "## Plots"]
    for file, caption in CAPTIONS.items():
        if file in skipped:
            lines.append(f"- `{file}` skipped: {skipped[file]}")
            continue
        lines += [f"![{file}]({file})", "", f"**How to read this.** {caption} *Takeaway:* [TODO Nithin]", ""]
    lines += ["## Verdict", "- Effect: [TODO Nithin: helps / hurts / inconclusive]",
              "- Size: [TODO Nithin: big / modest / no effect / too early to tell]",
              "- Gaps under 0.8 pt are ties (seed spread 0.3 to 0.8 pt, T15).",
              "- Winners go to 3-seed reruns on 50k, tested once."]
    return "\n".join(lines) + "\n"


def write_report(cfg: DictConfig, storage, tracker) -> Path:
    """tune.mode=report: write every report file, clean checkpoints, finish the MLflow parent run."""
    study = optuna.load_study(study_name=cfg.tune.study.name, storage=storage)
    out_dir = Path(cfg.tune.report.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    study.trials_dataframe().to_csv(out_dir / "trials.csv", index=False)
    skipped = save_plots(study, out_dir)
    zombies = zombie_trials(study)
    if zombies:
        print(f"[tune] trials still RUNNING (not changed): {zombies}", flush=True)
    best = best_complete(study)
    keep = best.user_attrs.get("checkpoint_path") if best else None
    keep = str(Path(keep).resolve()) if keep else None
    deleted = clean_checkpoints(Path(cfg.tune.paths.checkpoint_dir) / study.study_name, keep)
    (out_dir / "RESULTS.md").write_text(results_markdown(cfg, study, skipped, zombies))
    print(f"[tune] report written to {out_dir}; deleted {len(deleted)} checkpoints, kept {keep}", flush=True)
    parent = study.user_attrs.get("mlflow_parent_run_id")
    if parent:
        tracker.finish_parent(parent, out_dir, keep, best.user_attrs.get("mlflow_run_id") if best else None)
    return out_dir
