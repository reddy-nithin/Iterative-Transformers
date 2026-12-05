"""The objective of src.tune through the REAL run_training on CPU, with fake data (spec 11.4).

Model card 2p4 (2+4, the smallest), 1 to 2 epochs, 32 train / 32 val fake images, batch 16, no workers.
"""
import math

import optuna
import pytest
import torch

import src.tune as tune
from tests.tune_support import compose_tune, install_fake_data

FIXED = {"lr": 5.0e-4, "weight_decay": 0.05, "warmup_epochs": 1}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """Fake data, no throughput timing, MLflow and run outputs under tmp_path."""
    splits = install_fake_data(monkeypatch)
    monkeypatch.setattr("src.train_core.measure_throughput", lambda model, device: 0.0)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/m.db")
    monkeypatch.setenv("ITERTF_MLFLOW_ARTIFACT_ROOT", str(tmp_path / "art"))
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    return tmp_path, splits


def make(tmp_path, epochs=1, extra=()):
    """(cfg, choices, tracker) for a study-mode objective under tmp_path."""
    cfg, choices = compose_tune(["model=2p4", f"epochs={epochs}", "subset=32", "batch_size=16", "num_workers=0",
                                 f"tune.paths.runs_root={tmp_path}/runs", "tune.mlflow.experiment=tune-test",
                                 *extra])
    tracker = tune.TuneTracker(True, "tune-test", 30)
    tracker.setup()
    return cfg, choices, tracker


def mlflow_runs(tmp_path):
    import mlflow
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path}/m.db")
    experiment = client.get_experiment_by_name("tune-test")
    return client, client.search_runs([experiment.experiment_id])


def test_objective_scores_logs_and_labels_files(setup):
    tmp_path, splits = setup
    cfg, choices, tracker = make(tmp_path)
    value = tune.make_objective(cfg, choices, tracker)(optuna.trial.FixedTrial(dict(FIXED)))
    assert 0.0 <= value <= 100.0
    assert set(splits) == {"train"} and len(splits) == 2
    client, runs = mlflow_runs(tmp_path)
    assert len(runs) == 1
    run = runs[0]
    metric_keys = {k for k in run.data.metrics if not k.startswith("system/")}
    assert metric_keys == {"val_acc", "val_loss", "best_val_acc", "train_loss", "train_acc", "lr", "epoch_time_s"}
    names = set(run.data.metrics) | set(run.data.params) | set(run.data.tags)
    assert not [n for n in names if n.startswith("test")]
    assert run.data.params["lr"] == "0.0005"
    assert {"task", "layout", "P", "T", "wave", "purpose", "study", "trial"} <= set(run.data.tags)
    assert run.data.tags["pruned"] == "false" and run.info.status == "FINISHED"
    assert run.inputs.dataset_inputs and run.inputs.dataset_inputs[0].dataset.name == "cifar100_val_seed0"
    trial_json = tmp_path / "runs/optuna/trial_json/unit_study/unroll_VALONLY_t000.json"
    text = trial_json.read_text()
    assert "best_val_acc" in text and "best_test_acc" not in text
    checkpoint = torch.load(tmp_path / "runs/checkpoints/tune/unit_study/trial_000.pt", weights_only=False)
    assert "val_acc" in checkpoint and not [k for k in checkpoint if str(k).startswith("test")]
    assert checkpoint["split_sha256"] and checkpoint["trial"] == 0 and checkpoint["best_val_acc"] == value


def test_mlflow_failure_does_not_crash(setup, monkeypatch, capsys):
    tmp_path, _ = setup
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:////proc/itertf-tune-test/m.db")
    cfg, choices, tracker = make(tmp_path)
    value = tune.make_objective(cfg, choices, tracker)(optuna.trial.FixedTrial(dict(FIXED)))
    assert 0.0 <= value <= 100.0
    assert capsys.readouterr().err.count("[mlflow] WARNING") == 1


def study_with(tmp_path, pruner):
    storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(str(tmp_path / "j.log")))
    study = optuna.create_study(study_name="unit_study", storage=storage, direction="maximize", pruner=pruner)
    study.enqueue_trial(dict(FIXED))
    return study


def test_pruned_trial_stops_and_cleans_up(setup):
    tmp_path, _ = setup
    cfg, choices, tracker = make(tmp_path, epochs=2)
    study = study_with(tmp_path, optuna.pruners.ThresholdPruner(lower=101.0))
    study.optimize(tune.make_objective(cfg, choices, tracker), n_trials=1)
    assert study.trials[0].state == optuna.trial.TrialState.PRUNED
    assert list(study.trials[0].intermediate_values) == [1]  # stopped after epoch 1 of 2
    assert not (tmp_path / "runs/checkpoints/tune/unit_study/trial_000.pt").exists()
    assert not (tmp_path / "runs/optuna/trial_json/unit_study/unroll_VALONLY_t000.json").exists()
    _, runs = mlflow_runs(tmp_path)
    assert runs[0].data.tags["pruned"] == "true" and runs[0].info.status == "FINISHED"


def test_diverged_trial_is_pruned(setup, monkeypatch):
    tmp_path, _ = setup
    original = tune.make_on_epoch

    def nan_loss(trial, tracker, state):
        inner = original(trial, tracker, state)
        return lambda rec: inner({**rec, "train_loss": math.nan})

    monkeypatch.setattr(tune, "make_on_epoch", nan_loss)
    cfg, choices, tracker = make(tmp_path, epochs=2)
    study = study_with(tmp_path, optuna.pruners.NopPruner())
    study.optimize(tune.make_objective(cfg, choices, tracker), n_trials=1)
    assert study.trials[0].state == optuna.trial.TrialState.PRUNED
    _, runs = mlflow_runs(tmp_path)
    assert runs[0].data.tags["diverged"] == "true"


def test_objective_requests_only_train_split_and_never_default_loaders(setup, monkeypatch):
    tmp_path, splits = setup
    called = []
    monkeypatch.setattr("src.data.make_loaders", lambda *a, **k: called.append(1))
    cfg, choices, tracker = make(tmp_path, extra=("tune.mlflow.enabled=false",))
    tracker = tune.TuneTracker(False)
    tune.make_objective(cfg, choices, tracker)(optuna.trial.FixedTrial(dict(FIXED)))
    assert splits == ["train", "train"] and not called
