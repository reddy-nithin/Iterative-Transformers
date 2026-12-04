"""Tests for src.mlflow_log (CPU only; every test that logs uses a throwaway SQLite store in tmp_path)."""
import argparse
import json

import pytest

from src.mlflow_log import NullTracker, Tracker, epoch_metrics, launch_command, parse_tags, start_tracking

GOOD_TAGS = "task=T42,wave=4,purpose=hypothesis"


def make_args(tmp_path, **overrides) -> argparse.Namespace:
    """Minimal train.py-like args with MLflow on."""
    values = dict(model="unroll", tag="_test", lr=5e-4, unique_blocks=3, out_dir=str(tmp_path / "out"),
                  save_checkpoint=None, mlflow=True, mlflow_tags=GOOD_TAGS, mlflow_experiment="itertf-test",
                  mlflow_run_name=None)
    values.update(overrides)
    return argparse.Namespace(**values)


@pytest.fixture
def temp_store(tmp_path, monkeypatch):
    """Point MLflow at a fresh SQLite file and artifact root under tmp_path; returns the tracking URI."""
    uri = f"sqlite:///{tmp_path}/m.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("ITERTF_MLFLOW_ARTIFACT_ROOT", str(tmp_path / "art"))
    monkeypatch.setenv("MLFLOW_SYSTEM_METRICS_SAMPLING_INTERVAL", "1")
    return uri


# --- parse_tags ---------------------------------------------------------------------------------------------------

def test_parse_tags_good_and_extra_keys_kept():
    assert parse_tags(" task=T42 , wave=4,purpose=hypothesis,arm=a,layout=2+10") == {
        "task": "T42", "wave": "4", "purpose": "hypothesis", "arm": "a", "layout": "2+10"}


def test_parse_tags_accepts_tooling_task():
    assert parse_tags("task=tooling,wave=s1,purpose=smoke")["task"] == "tooling"


@pytest.mark.parametrize("text", [
    "task=T42,wave=4",                         # purpose missing
    "task=42,wave=4,purpose=x",                # task not a T-ID
    "task=T42,wave=4,purpose=x,a=1,a=2",       # key repeats
    "task=T42,wave=4,purpose=x,oops",          # piece without '='
    "task=T42,wave=,purpose=x",                # empty value
])
def test_parse_tags_rejects_bad_input(text):
    with pytest.raises(ValueError):
        parse_tags(text)


# --- epoch_metrics ------------------------------------------------------------------------------------------------

def test_epoch_metrics_keeps_numbers_drops_epoch_strings_bools():
    rec = {"epoch": 3, "test_acc": 50.0, "train_loss": 2, "eta": 0.5, "note": "x", "flag": True}
    assert epoch_metrics(rec) == {"test_acc": 50.0, "train_loss": 2.0, "eta": 0.5}


# --- start_tracking validation ------------------------------------------------------------------------------------

def test_flag_off_returns_null_tracker(tmp_path):
    tracker = start_tracking(make_args(tmp_path, mlflow=False, mlflow_tags=None), "unroll_test")
    assert type(tracker) is NullTracker


def test_flag_off_with_tags_raises(tmp_path):
    with pytest.raises(ValueError, match="needs --mlflow"):
        start_tracking(make_args(tmp_path, mlflow=False), "unroll_test")


def test_flag_on_without_tags_raises(tmp_path, temp_store):
    with pytest.raises(ValueError, match="--mlflow-tags"):
        start_tracking(make_args(tmp_path, mlflow_tags=None), "unroll_test")


def test_flag_on_without_tracking_uri_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    with pytest.raises(ValueError, match="MLFLOW_TRACKING_URI"):
        start_tracking(make_args(tmp_path), "unroll_test")


# --- happy path ---------------------------------------------------------------------------------------------------

def run_small_tracked_job(tmp_path) -> tuple[str, str]:
    """Start, log info + 2 epochs, finish with a JSON holding a 3-loop curve. Returns (run_id, json_path)."""
    import mlflow
    tracker = start_tracking(make_args(tmp_path), "unroll_test")
    assert isinstance(tracker, Tracker)
    run_id = mlflow.active_run().info.run_id
    tracker.log_info({"params": 1539940, "gflops": 2.5, "throughput_img_s": 1000.0})
    history = []
    for epoch in (1, 2):
        rec = {"epoch": epoch, "train_loss": 3.0 / epoch, "test_acc": 10.0 * epoch, "lr": 1e-4}
        history.append(rec)
        tracker.log_epoch(rec)
    info = {"history": history, "final_test_acc": 20.0, "best_test_acc": 20.0, "per_loop_test_acc": [5.0, 12.0, 20.0]}
    json_path = tmp_path / "unroll_test.json"
    json_path.write_text(json.dumps(info))
    tracker.finish(info, json_path)
    return run_id, str(json_path)


def test_happy_path_reads_back(tmp_path, temp_store):
    import mlflow
    run_id, _ = run_small_tracked_job(tmp_path)
    client = mlflow.MlflowClient(tracking_uri=temp_store)
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    for tag in ("task", "wave", "purpose", "git_commit", "results_json", "checkpoint_path", "launch_command"):
        assert tag in run.data.tags
    assert run.data.tags["checkpoint_path"] == "none"
    assert run.data.params["lr"] == "0.0005"
    assert [m.step for m in client.get_metric_history(run_id, "test_acc")] == [1, 2]
    assert [m.step for m in client.get_metric_history(run_id, "per_loop_test_acc")] == [1, 2, 3]
    assert run.data.metrics["params_M"] == pytest.approx(1.53994)
    assert [a.path for a in client.list_artifacts(run_id)] == ["unroll_test.json"]
    assert run.info.artifact_uri.startswith(str(tmp_path / "art" / "itertf-test"))


def test_run_name_override(tmp_path, temp_store):
    import mlflow
    tracker = start_tracking(make_args(tmp_path, mlflow_run_name="T43-a-s0"), "unroll_test")
    assert mlflow.active_run().info.run_name == "T43-a-s0"
    tracker.finish({"history": [{"epoch": 1}], "final_test_acc": 1.0, "best_test_acc": 1.0},
                   tmp_path / "missing.json")  # missing file: only a warning, run still ends
    assert mlflow.active_run() is None


# --- failure tolerance --------------------------------------------------------------------------------------------

def test_unwritable_store_gives_null_tracker(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:////proc/itertf-mlflow-test/m.db")
    monkeypatch.setenv("ITERTF_MLFLOW_ARTIFACT_ROOT", str(tmp_path / "art"))
    tracker = start_tracking(make_args(tmp_path), "unroll_test")
    assert type(tracker) is NullTracker
    assert "[mlflow] WARNING" in capsys.readouterr().err


def test_log_epoch_failure_warns_once(tmp_path, temp_store, monkeypatch, capsys):
    import mlflow
    tracker = start_tracking(make_args(tmp_path), "unroll_test")
    assert isinstance(tracker, Tracker)

    def broken(*args, **kwargs):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(mlflow, "log_metrics", broken)
    tracker.log_epoch({"epoch": 1, "test_acc": 1.0})
    tracker.log_epoch({"epoch": 2, "test_acc": 2.0})
    err = capsys.readouterr().err
    assert err.count("[mlflow] WARNING: log_epoch failed") == 1
    mlflow.end_run()
    tracker.finished = True  # the run is closed; keep the atexit handler quiet


# --- Session 2: Hydra provenance, launch command, val-prefixed runs -----------------------------------------------

def test_hydra_run_dir_tag_and_artifacts(tmp_path, temp_store, monkeypatch):
    import mlflow
    run_dir = tmp_path / "hydra_run"
    (run_dir / ".hydra").mkdir(parents=True)
    (run_dir / ".hydra" / "config.yaml").write_text("lr: 0.0005\n")
    monkeypatch.setenv("ITERTF_HYDRA_RUN_DIR", str(run_dir))
    run_id, _ = run_small_tracked_job(tmp_path)
    client = mlflow.MlflowClient(tracking_uri=temp_store)
    assert client.get_run(run_id).data.tags["hydra_run_dir"] == str(run_dir)
    assert [a.path for a in client.list_artifacts(run_id, "hydra")] == ["hydra/config.yaml"]


def test_launch_command_names_the_entry_module(monkeypatch):
    import sys
    import types
    fake_main = types.ModuleType("__main__")
    fake_main.__spec__ = types.SimpleNamespace(name="src.train_h")
    monkeypatch.setitem(sys.modules, "__main__", fake_main)
    monkeypatch.setattr("sys.argv", ["/x/src/train_h.py", "a=1", "b=x y"])
    assert launch_command() == "python -m src.train_h a=1 'b=x y'"


def test_finish_logs_val_keys_without_warning(tmp_path, temp_store, capsys):
    import mlflow
    tracker = start_tracking(make_args(tmp_path), "unroll_test")
    run_id = mlflow.active_run().info.run_id
    json_path = tmp_path / "unroll_test.json"
    info = {"history": [{"epoch": 1}], "final_val_acc": 3.0, "best_val_acc": 4.0, "per_loop_val_acc": [1.0, 2.0]}
    json_path.write_text(json.dumps(info))
    tracker.finish(info, json_path)
    metrics = mlflow.MlflowClient(tracking_uri=temp_store).get_run(run_id).data.metrics
    assert {"final_val_acc", "best_val_acc", "per_loop_val_acc"} <= set(metrics)
    assert not any(k.startswith(("final_test", "best_test", "per_loop_test")) for k in metrics)
    assert "[mlflow] WARNING" not in capsys.readouterr().err


# --- Session 3: a crashed job closes its run (Hydra multirun keeps the process alive) -----------------------------

def test_crash_in_run_training_ends_the_run_failed(tmp_path, temp_store, monkeypatch):
    import mlflow

    from src.train import parse_args
    from src.train_core import run_training

    def broken_loaders(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("src.train_core.make_loaders", broken_loaders)
    args = parse_args(["--model", "unroll", "--unique-blocks", "3", "--body-loops", "2", "--out-dir", str(tmp_path),
                       "--mlflow", "--mlflow-tags", GOOD_TAGS, "--mlflow-experiment", "itertf-test"])
    with pytest.raises(RuntimeError, match="boom"):
        run_training(args)
    assert mlflow.active_run() is None
    runs = mlflow.MlflowClient(tracking_uri=temp_store).search_runs(
        [mlflow.get_experiment_by_name("itertf-test").experiment_id])
    assert [r.info.status for r in runs] == ["FAILED"]


def test_append_analysis_finds_run_by_tags(tmp_path, temp_store, capsys):
    import mlflow

    from src.mlflow_log import append_analysis, find_training_run
    tags = "task=T43,wave=4,purpose=hypothesis,arm=a"
    tracker = start_tracking(make_args(tmp_path, mlflow_tags=tags, seed=0), "unroll_test")
    run_id = mlflow.active_run().info.run_id
    tracker.finish({"history": [{"epoch": 1}], "final_test_acc": 1.0, "best_test_acc": 1.0}, tmp_path / "none.json")
    artifact = tmp_path / "plot.txt"
    artifact.write_text("x")
    assert append_analysis("T43", "a", {"alpha_mean": {1: 0.9, 2: 0.8}}, {"exit_tau": 0.5}, [artifact],
                           experiment="itertf-test")
    client = mlflow.MlflowClient(tracking_uri=temp_store)
    assert [(m.step, m.value) for m in client.get_metric_history(run_id, "alpha_mean")] == [(1, 0.9), (2, 0.8)]
    assert client.get_run(run_id).data.metrics["exit_tau"] == 0.5
    assert client.get_run(run_id).info.status == "FINISHED"
    assert [a.path for a in client.list_artifacts(run_id, "analysis")] == ["analysis/plot.txt"]
    with pytest.raises(LookupError):
        find_training_run(mlflow, "T43", "b", experiment="itertf-test")
    assert not append_analysis("T43", "b", {}, {}, [], experiment="itertf-test")  # no match: warning only
    assert "[mlflow] WARNING" in capsys.readouterr().err
