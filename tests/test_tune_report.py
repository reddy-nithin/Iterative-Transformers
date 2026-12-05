"""End-of-study report (spec 9 and 11.5)."""
import optuna
from optuna.distributions import FloatDistribution, IntDistribution
from optuna.trial import TrialState, create_trial

import src.tune as tune
from src.tune_report import edge_flags, write_report
from tests.tune_support import compose_tune

SPACE = {"lr": {"low": 1.0e-4, "high": 2.0e-3}, "weight_decay": {"low": 1.0e-2, "high": 2.0e-1},
         "warmup_epochs": {"low": 0, "high": 3}}
DISTRIBUTIONS = {"lr": FloatDistribution(1.0e-4, 2.0e-3, log=True),
                 "weight_decay": FloatDistribution(1.0e-2, 2.0e-1, log=True),
                 "warmup_epochs": IntDistribution(0, 3)}


def test_edge_flags():
    assert any("LOW" in f for f in edge_flags({"lr": 1.1e-4}, SPACE))
    assert any("HIGH" in f for f in edge_flags({"lr": 1.9e-3}, SPACE))
    assert edge_flags({"lr": 5.0e-4, "weight_decay": 0.05, "warmup_epochs": 1}, SPACE) == []
    assert edge_flags({"warmup_epochs": 0}, SPACE) and edge_flags({"warmup_epochs": 3}, SPACE)


def filled_study(tmp_path, checkpoint_dir=None) -> optuna.storages.JournalStorage:
    """6 complete + 2 pruned trials with intermediate values, in a journal under tmp_path."""
    storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(str(tmp_path / "j.log")))
    study = optuna.create_study(study_name="unit_study", storage=storage, direction="maximize")
    for i in range(8):
        pruned = i >= 6
        params = {"lr": 1.5e-4 * (1 + i), "weight_decay": 0.02 * (1 + i % 4), "warmup_epochs": i % 4}
        steps = {1: 10.0 + i, 2: 20.0 + i} if not pruned else {1: 5.0}
        study.add_trial(create_trial(
            params=params, distributions=DISTRIBUTIONS, value=None if pruned else 20.0 + i,
            state=TrialState.PRUNED if pruned else TrialState.COMPLETE, intermediate_values=steps,
            user_attrs={} if pruned else {"best_val_acc": 20.0 + i, "final_val_acc": 19.5 + i, "best_epoch": 2,
                                          "mlflow_run_id": f"run{i}",
                                          "checkpoint_path": str(checkpoint_dir / f"trial_{i:03d}.pt")
                                          if checkpoint_dir else None}))
    return storage


def test_report_files(tmp_path):
    cfg, _ = compose_tune([f"tune.paths.runs_root={tmp_path}/runs"])
    write_report(cfg, filled_study(tmp_path), tune.TuneTracker(False))
    out = tmp_path / "runs/optuna/reports/unit_study"
    for name in ("trials.csv", "history.png", "importances.png", "slice.png", "intermediate.png", "RESULTS.md"):
        assert (out / name).exists(), name
    text = (out / "RESULTS.md").read_text()
    assert "VAL-ONLY" in text and "| 5 |" in text and "How to read this" in text and "[TODO Nithin]" in text


def test_report_keeps_only_best_checkpoint(tmp_path):
    cfg, _ = compose_tune([f"tune.paths.runs_root={tmp_path}/runs"])
    folder = tmp_path / "runs/checkpoints/tune/unit_study"
    folder.mkdir(parents=True)
    for i in range(6):
        (folder / f"trial_{i:03d}.pt").write_text("x")
    storage = filled_study(tmp_path, folder)
    write_report(cfg, storage, tune.TuneTracker(False))
    assert sorted(p.name for p in folder.iterdir()) == ["trial_005.pt"]
