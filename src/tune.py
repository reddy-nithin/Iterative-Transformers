"""Optuna tuning of lr, weight decay and warmup on the fixed 45k / 5k CIFAR-100 TRAIN split (Session 4).

tune.py has no training loop: every run goes through src.train_core.run_training (the loop src.train and src.train_h
use), with tune's own loaders and a per-epoch callback that reports best-so-far val accuracy to Optuna.

VAL-ONLY RULE: every number here is a val accuracy of a model trained on 45,000 images. Never compare it with, or put
it in one table with, a test number (73.79, 85.08, ...). Winners are retrained on all 50,000 images with 3 seeds and
tested once, later.

Modes (tune.mode): study | fixed | canary | report | equivalence. Example (from ~/itertf):
    CUDA_VISIBLE_DEVICES=0 python -m src.tune model=2p10 tune.study.name=T4x_recipe_2p10 tune.study.n_trials=4 \
      tune.tags.task=T4x tune.tags.wave=<w> tune.tags.purpose=study
PARALLEL LAUNCH RULE: enqueueing the recipe trial and creating the MLflow parent run are not race-safe. Start the
GPU 0 worker first, wait for its log line "trial 0 started", then start the others (each with its own
tune.study.sampler_seed).
"""
# THE TEST-SET GUARD (read before editing). run_training(args) without `loaders=` falls back to make_loaders, whose
# second loader is the CIFAR-100 TEST set. So: (1) `_train` holds the one run_training call and always passes
# `loaders=` explicitly; (2) loaders must carry the marks set by src.tune_data (role + split SHA-256); (3) while a
# non-equivalence run trains, the default loader builder in src.train_core is replaced by one that raises; (4)
# `loaders=None` is allowed only in equivalence mode (1 to 2 epochs, <= 2048 images, no study, no MLflow, no
# checkpoint, output under /tmp). tests/test_tune_guard.py checks all of this on the source and at run time.
import argparse
import contextlib
import datetime
import gc
import hashlib
import json
import math
import os
import platform
import re
import socket
import subprocess
import sys
import unittest.mock
from pathlib import Path

import hydra
import optuna
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

import src.train_core
from src.mlflow_log import DEFAULT_ARTIFACT_ROOT, epoch_metrics
from src.train import check_options
from src.train_core import run_training
from src.train_h import cfg_to_args
from src.tune_data import load_val_indices, make_tune_loaders, tune_data_config

MODES = ("study", "fixed", "canary", "report", "equivalence")
PURPOSES = ("study", "smoke", "canary", "equivalence")
STUDY_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{2,80}$")
TASK_RE = re.compile(r"^T\d+$")
TASK_PREFIX_RE = re.compile(r"^(T\d+)_")
REQUIRED_CARDS = {"recipe": "t11d", "loss": "final_only", "ema": "none", "gate": "none", "halting": "none",
                  "distill": "none", "loop_extras": "none"}
RECIPE = {"lr": 5.0e-4, "weight_decay": 0.05, "warmup_epochs": 1}
TUNE_KNOBS = tuple(RECIPE)
EQ_OUT_DIR = "/tmp/itertf-s4/eq"
EQ_TAG = "_eqB"
EQ_MAX_SUBSET, EQ_MAX_EPOCHS = 2048, 2
EQUIVALENCE_PREFIX = "test"  # same names as src.train, so the two results JSONs compare key by key
VAL_PREFIX = "val"
EPOCH_KEYS = ("val_acc", "val_loss", "train_loss", "train_acc", "lr", "epoch_time_s")
VAL_ONLY_NOTE = "val acc, 45k train; never compare with test numbers"
VAL_ONLY_BANNER = ("=" * 100 + "\nVAL-ONLY: every number from this run is a val accuracy (5k images carved from the "
                   "CIFAR-100 TRAIN set; the model trains on the other 45k).\nNever compare it with, or put it in "
                   "one table with, a test number such as 73.79 or 85.08. Winners are retrained on 50k\nwith 3 seeds "
                   "and tested once, later.\n" + "=" * 100)
EXPERIMENT_NOTE = "Optuna tuning runs. val_acc = 5k val split carved from CIFAR-100 TRAIN; never compare with test."
EDGE_LOW, EDGE_HIGH = 0.10, 0.90
LIBRARIES = ("torch", "timm", "optuna", "mlflow", "hydra-core", "omegaconf", "numpy")


class Refusal(Exception):
    """A start-up check failed: print the reason and exit with code 2."""


# ---------------------------------------------------------------------------------------------------------------
# args
# ---------------------------------------------------------------------------------------------------------------

def base_args(cfg: DictConfig) -> argparse.Namespace:
    """cfg_to_args(cfg without the `tune` key), then fixed tune settings: mlflow off, no tags."""
    container = OmegaConf.to_container(cfg, resolve=True)
    container.pop("tune", None)
    container.pop("hydra", None)
    args = cfg_to_args(OmegaConf.create(container))
    return argparse.Namespace(**{**vars(args), "mlflow": False, "mlflow_tags": None})


def build_trial_args(cfg: DictConfig, *, lr: float, weight_decay: float, warmup_epochs: int, out_dir: str | None,
                     tag: str, save_checkpoint: str | None, epochs: int | None = None) -> argparse.Namespace:
    """A NEW Namespace with the tuned knobs and the run's output settings; never mutates the base Namespace."""
    base = vars(base_args(cfg))
    overrides = {"lr": float(lr), "weight_decay": float(weight_decay), "warmup_epochs": int(warmup_epochs),
                 "out_dir": out_dir, "tag": tag, "save_checkpoint": save_checkpoint}
    if epochs is not None:
        overrides["epochs"] = int(epochs)
    return argparse.Namespace(**{**base, **overrides})


# ---------------------------------------------------------------------------------------------------------------
# start-up checks
# ---------------------------------------------------------------------------------------------------------------

def dirty_tracked_files(repo: str = ".") -> list[str]:
    """Tracked files with uncommitted edits (untracked files do not count)."""
    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo, capture_output=True,
                         text=True, check=True).stdout
    return [line[3:] for line in out.splitlines() if line.strip()]


def git_commit(repo: str = ".") -> str:
    """HEAD sha."""
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                          check=True).stdout.strip()


def required_value(cfg: DictConfig, key: str) -> str:
    """A mandatory string under `tune`; Refusal if missing (???) or empty."""
    if OmegaConf.is_missing(cfg, key) or OmegaConf.select(cfg, key) in (None, ""):
        raise Refusal(f"{key} must be set (e.g. {key}=...)")
    return str(OmegaConf.select(cfg, key))


def check_names_and_tags(cfg: DictConfig) -> None:
    """Study name pattern, required tags, purpose, task format, T<n>_ prefix = task."""
    name = required_value(cfg, "tune.study.name")
    task, _, purpose = (required_value(cfg, f"tune.tags.{k}") for k in ("task", "wave", "purpose"))
    if not STUDY_NAME_RE.match(name):
        raise Refusal(f"tune.study.name {name!r} must match {STUDY_NAME_RE.pattern}")
    if purpose not in PURPOSES:
        raise Refusal(f"tune.tags.purpose must be one of {PURPOSES}, got {purpose!r}")
    if task != "tooling" and not TASK_RE.match(task):
        raise Refusal(f"tune.tags.task must be 'tooling' or T<n>, got {task!r}")
    prefix = TASK_PREFIX_RE.match(name)
    if prefix and prefix.group(1) != task:
        raise Refusal(f"study {name!r} starts with {prefix.group(1)} but tune.tags.task={task}")


def check_cards(cfg: DictConfig, choices: dict) -> None:
    """Only the T11-d recipe with final-only loss and no Session 3 extras; the model card must have layout info."""
    model = choices.get("model")
    if model not in cfg.tune.layout_info:
        raise Refusal(f"model card {model!r} is not in tune.layout_info {list(cfg.tune.layout_info)}")
    for group, wanted in REQUIRED_CARDS.items():
        if choices.get(group) != wanted:
            raise Refusal(f"card {group}={choices.get(group)!r}: tune.py only runs {group}={wanted} "
                          "(other cards change the model or what train_loss means)")
    if cfg.readout_loss != "none":
        raise Refusal(f"readout_loss must be none, got {cfg.readout_loss!r}")


def check_equivalence_limits(subset: int, epochs: int) -> None:
    """Equivalence runs score on the TEST set, so they must stay tiny and throw-away."""
    if not 0 < subset <= EQ_MAX_SUBSET or epochs > EQ_MAX_EPOCHS:
        raise Refusal(f"equivalence mode needs 0 < subset <= {EQ_MAX_SUBSET} and epochs <= {EQ_MAX_EPOCHS} "
                      f"(got subset={subset}, epochs={epochs})")


def check_canary(cfg: DictConfig, choices: dict) -> None:
    """The canary is always the same run: 2p10, recipe values, seed 0, full data."""
    if choices.get("model") != "2p10" or int(cfg.subset) != 0 or int(cfg.seed) != 0:
        raise Refusal("canary needs model=2p10, subset=0, seed=0")
    if any(not math.isclose(float(cfg[k]), v) for k, v in RECIPE.items()):
        raise Refusal(f"canary needs the recipe values {RECIPE}")


def startup_checks(cfg: DictConfig, choices: dict, repo: str = ".") -> None:
    """Spec 8.2 checks that need no study. Raises Refusal."""
    mode = cfg.tune.mode
    if mode not in MODES:
        raise Refusal(f"tune.mode must be one of {MODES}, got {mode!r}")
    if not (Path(repo) / "src" / "tune.py").exists():
        raise Refusal("launch from ~/itertf (paths like data/ and splits/ are relative)")
    dirty = dirty_tracked_files(repo)
    if dirty:
        raise Refusal(f"tracked files have uncommitted edits, commit first: {dirty}")
    check_names_and_tags(cfg)
    purpose = cfg.tune.tags.purpose
    if int(cfg.subset) > 0 and purpose not in ("smoke", "equivalence"):
        raise Refusal(f"subset > 0 is only for purpose smoke or equivalence (got {purpose})")
    check_cards(cfg, choices)
    if mode == "equivalence":
        check_equivalence_limits(int(cfg.subset), int(cfg.epochs))
        return
    runs = Path(cfg.tune.paths.runs_root)
    if not runs.exists() or not str(runs.resolve()).startswith("/storage/"):
        raise Refusal(f"{runs} must exist and point under /storage/ (Session 1 not done?)")
    if cfg.tune.mlflow.enabled and not os.environ.get("MLFLOW_TRACKING_URI"):
        raise Refusal("MLFLOW_TRACKING_URI is not set (it is in ~/.bashrc); a study without logging is refused")
    if mode == "canary":
        check_canary(cfg, choices)


def library_versions() -> dict:
    """Versions that must not change inside one study."""
    from importlib.metadata import version
    versions = {"python": platform.python_version(), "torch_cuda": str(torch.version.cuda),
                "cudnn": str(torch.backends.cudnn.version())}
    for name in LIBRARIES:
        versions[name] = version(name)
    return versions


def config_hash(cfg: DictConfig) -> str:
    """SHA-256 of the resolved config minus per-worker settings (n_trials, sampler_seed, mode) and the tuned knobs."""
    container = OmegaConf.to_container(cfg, resolve=True)
    container.pop("hydra", None)
    for key in TUNE_KNOBS:
        container.pop(key, None)
    study = container["tune"]["study"]
    for key in ("n_trials", "sampler_seed"):
        study.pop(key, None)
    container["tune"].pop("mode", None)
    return hashlib.sha256(json.dumps(container, sort_keys=True, default=str).encode()).hexdigest()


def check_join(study: optuna.Study, commit: str, cfg_hash: str, versions: dict) -> None:
    """One study = one question: code, versions and fixed settings can't change mid-study."""
    attrs = study.user_attrs
    mine = {"git_commit": commit, "config_hash": cfg_hash, "versions": versions}
    changed = [k for k, v in mine.items() if k in attrs and attrs[k] != v]
    if changed:
        raise Refusal(f"study {study.study_name!r} was started with a different {changed}; one study = one question; "
                      "code, versions and fixed settings can't change mid-study; use a new study name")


# ---------------------------------------------------------------------------------------------------------------
# the guard and the one training call
# ---------------------------------------------------------------------------------------------------------------

def _refuse_default_loaders(*args, **kwargs):
    """Stands in for the default loader builder while a tune run trains."""
    raise RuntimeError("tune run reached the default loader builder: this would score on the CIFAR-100 TEST set")


@contextlib.contextmanager
def _forbid_default_loaders():
    """While active, src.train_core's default loader builder raises instead of building test-set loaders."""
    with unittest.mock.patch.object(src.train_core, "make_loaders", _refuse_default_loaders):
        yield


def _check_marks(loaders: tuple, split_sha: str) -> None:
    """Refuse loaders that src.tune_data did not build for this split."""
    roles = tuple(getattr(loader.dataset, "itertf_role", None) for loader in loaders)
    shas = {getattr(loader.dataset, "split_sha256", None) for loader in loaders}
    if roles != ("tune_train", "tune_val") or shas != {split_sha}:
        raise RuntimeError(f"tune loaders must come from src.tune_data (roles {roles}, split sha {shas})")


def _train(args: argparse.Namespace, loaders, on_epoch, mode: str, split_sha: str | None) -> dict:
    """The only run_training call in tune.py. loaders=None only in equivalence mode (scores on test, by design)."""
    if loaders is None:
        if mode != "equivalence":
            raise RuntimeError("loaders=None outside equivalence mode would score on the CIFAR-100 TEST set")
        check_equivalence_limits(int(args.subset), int(args.epochs))
        if args.mlflow or args.save_checkpoint or args.out_dir != EQ_OUT_DIR:
            raise RuntimeError("equivalence runs must have mlflow off, no checkpoint and out_dir under /tmp")
        prefix, guard = EQUIVALENCE_PREFIX, contextlib.nullcontext()
    else:
        _check_marks(loaders, split_sha)
        prefix, guard = VAL_PREFIX, _forbid_default_loaders()
    with guard:
        return run_training(args, loaders=loaders, on_epoch=on_epoch, metric_prefix=prefix)


def _train_on_val(args: argparse.Namespace, split_file: str, on_epoch, mode: str) -> dict:
    """Every study, fixed and canary run: build the marked 45k / 5k loaders, then train."""
    _, split_sha = load_val_indices(split_file)
    loaders = make_tune_loaders(tune_data_config(args), root=args.data_root, batch_size=args.batch_size,
                                num_workers=args.num_workers, split_file=split_file, subset=args.subset,
                                seed=args.seed)
    try:
        return _train(args, loaders, on_epoch, mode, split_sha)
    finally:
        del loaders


def _equivalence_run(cfg: DictConfig) -> Path:
    """Spec 6.2: the recipe through tune's args builder and the default loaders (TEST set), 1-2 epochs, tiny subset.
    Returns the results JSON path; its numbers are thrown away after the comparison."""
    base = base_args(cfg)
    args = build_trial_args(cfg, lr=base.lr, weight_decay=base.weight_decay, warmup_epochs=base.warmup_epochs,
                            out_dir=EQ_OUT_DIR, tag=EQ_TAG, save_checkpoint=None)
    check_options(args)
    Path(EQ_OUT_DIR).mkdir(parents=True, exist_ok=True)
    _train(args, None, None, "equivalence", None)
    path = Path(EQ_OUT_DIR) / f"{args.model}{args.tag}.json"
    print(f"[tune] equivalence results: {path}", flush=True)
    return path


# ---------------------------------------------------------------------------------------------------------------
# MLflow (never kills or changes a trial)
# ---------------------------------------------------------------------------------------------------------------

class TuneTracker:
    """All MLflow calls of tune.py. Any MLflow error prints one warning per method and training continues."""

    def __init__(self, enabled: bool, experiment: str = "itertf-optuna", interval_s: int = 30):
        self.enabled, self.experiment, self.interval_s = enabled, experiment, interval_s
        self.experiment_id: str | None = None
        self.run_id: str | None = None
        self._warned: set[str] = set()

    def _warn(self, what: str, error: Exception) -> None:
        if what not in self._warned:
            self._warned.add(what)
            print(f"[mlflow] WARNING: {what} failed: {error!r}; training continues without MLflow", file=sys.stderr,
                  flush=True)

    def _call(self, what: str, fn, *args, **kwargs):
        if not self.enabled:
            return None
        try:
            return fn(*args, **kwargs)
        except Exception as error:  # noqa: BLE001 - MLflow must never stop a trial
            self._warn(what, error)
            return None

    @staticmethod
    def _mlflow():
        import mlflow
        return mlflow

    def setup(self) -> str | None:
        """Tracking URI, experiment (created with its own artifact folder), system-metrics interval. If this fails,
        the tracker switches itself off, so the run prints one warning instead of one per call."""
        experiment_id = self._call("setup", self._setup)
        if experiment_id is None:
            self.enabled = False
        return experiment_id

    def _setup(self) -> str:
        mlflow = self._mlflow()
        mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
        experiment = mlflow.get_experiment_by_name(self.experiment)
        if experiment is None:
            root = os.environ.get("ITERTF_MLFLOW_ARTIFACT_ROOT", DEFAULT_ARTIFACT_ROOT)
            self.experiment_id = mlflow.create_experiment(self.experiment,
                                                          artifact_location=f"{root}/{self.experiment}",
                                                          tags={"mlflow.note.content": EXPERIMENT_NOTE})
        else:
            self.experiment_id = experiment.experiment_id
        mlflow.set_system_metrics_sampling_interval(self.interval_s)
        return self.experiment_id

    def artifact_location(self) -> str | None:
        """Where this experiment stores artifacts (checked against the repo at start-up)."""
        return self._call("artifact_location",
                          lambda: self._mlflow().get_experiment(self.experiment_id).artifact_location)

    def create_parent(self, run_name: str, tags: dict, params: dict) -> str | None:
        """The one parent run of a study (stays RUNNING until report mode finishes it)."""
        def create() -> str:
            client = self._mlflow().MlflowClient()
            run = client.create_run(self.experiment_id, run_name=run_name,
                                    tags={**tags, "mlflow.note.content": VAL_ONLY_NOTE})
            for key, value in params.items():
                client.log_param(run.info.run_id, key, str(value)[:6000])
            return run.info.run_id
        return self._call("create_parent", create)

    def start_run(self, run_name: str, tags: dict, parent_id: str | None) -> None:
        """A child run (study trial) or a standalone run (fixed, canary), with system metrics."""
        def start() -> None:
            run = self._mlflow().start_run(experiment_id=self.experiment_id, run_name=run_name,
                                           parent_run_id=parent_id, tags=tags, log_system_metrics=True)
            self.run_id = run.info.run_id
        self._call("start_run", start)

    def log_params(self, params: dict) -> None:
        """Params as strings (each logged once)."""
        self._call("log_params", lambda: self._mlflow().log_params({k: str(v)[:6000] for k, v in params.items()}))

    def log_val_split(self, indices: list[int], source: str) -> None:
        """The 5k val indices as the run's dataset input (context "val")."""
        def log() -> None:
            import pandas as pd
            mlflow = self._mlflow()
            dataset = mlflow.data.from_pandas(pd.DataFrame({"cifar100_train_index": indices}), source=source,
                                              name="cifar100_val_seed0")
            mlflow.log_input(dataset, context="val")
        self._call("log_val_split", log)

    def log_epoch(self, rec: dict, best: float, step: int) -> None:
        """Per-epoch val and train numbers at step = epoch (1-based)."""
        numbers = epoch_metrics(rec)
        metrics = {k: numbers[k] for k in EPOCH_KEYS if k in numbers and math.isfinite(numbers[k])}
        if math.isfinite(best):
            metrics["best_val_acc"] = best
        self._call("log_epoch", lambda: self._mlflow().log_metrics(metrics, step=step))

    def set_tags(self, tags: dict) -> None:
        """Tags on the active run."""
        self._call("set_tags", lambda: self._mlflow().set_tags({k: str(v) for k, v in tags.items()}))

    def end_run(self, status: str = "FINISHED") -> None:
        """End the active run if there is one."""
        def end() -> None:
            mlflow = self._mlflow()
            if mlflow.active_run() is not None:
                mlflow.end_run(status=status)
        self._call("end_run", end)
        self.run_id = None

    def finish_parent(self, parent_id: str, report_dir: Path, best_checkpoint: str | None,
                      best_child: str | None) -> None:
        """Report files as artifacts on the parent, best_checkpoint tags, parent FINISHED."""
        def finish() -> None:
            client = self._mlflow().MlflowClient()
            client.log_artifacts(parent_id, str(report_dir), artifact_path="report")
            if best_checkpoint:
                client.set_tag(parent_id, "best_checkpoint", best_checkpoint)
                if best_child:
                    client.set_tag(best_child, "best_checkpoint", best_checkpoint)
            client.set_terminated(parent_id, status="FINISHED")
        self._call("finish_parent", finish)


# ---------------------------------------------------------------------------------------------------------------
# one trial
# ---------------------------------------------------------------------------------------------------------------

def new_state() -> dict:
    """Per-trial bookkeeping filled by the on_epoch callback."""
    return {"best": -math.inf, "best_epoch": 0, "last": None, "pruned": False, "diverged": False, "epochs_seen": 0}


def make_on_epoch(trial, tracker: TuneTracker, state: dict):
    """The callback handed to run_training: log, report best-so-far to Optuna, stop on NaN loss or a prune."""
    def on_epoch(rec: dict) -> bool:
        if "val_acc" not in rec or any(key.startswith("test") for key in rec):
            raise RuntimeError(f"tune epoch record must hold val_* names only, got {sorted(rec)}")
        step = int(rec["epoch"])
        if rec["val_acc"] > state["best"]:
            state["best"], state["best_epoch"] = float(rec["val_acc"]), step
        state["last"], state["epochs_seen"] = float(rec["val_acc"]), step
        tracker.log_epoch(rec, state["best"], step)
        if not math.isfinite(rec["train_loss"]):
            state["diverged"] = state["pruned"] = True
            return True
        trial.report(state["best"], step)
        if trial.should_prune():
            state["pruned"] = True
            return True
        return False
    return on_epoch


def run_tags(cfg: DictConfig, choices: dict) -> dict:
    """Tags every tune run carries."""
    layout = cfg.tune.layout_info[choices["model"]]
    return {"task": cfg.tune.tags.task, "wave": cfg.tune.tags.wave, "purpose": cfg.tune.tags.purpose,
            "study": cfg.tune.study.name, "layout": layout.layout, "P": str(layout.P), "T": str(layout.T),
            "card": choices["model"]}


def finish_checkpoint(path: str, extra: dict) -> None:
    """Rewrite a COMPLETE trial's checkpoint once with the split, study and val numbers (new dict, same path)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if any(str(key).startswith("test") for key in checkpoint):
        raise RuntimeError(f"tune checkpoint {path} carries a test* key")
    torch.save({**checkpoint, **extra}, path)


def remove_files(*paths) -> None:
    """Delete files that exist (pruned trial's checkpoint and trial JSON)."""
    for path in paths:
        if path and Path(path).exists():
            Path(path).unlink()


def trial_outputs(cfg: DictConfig, mode: str, number: int) -> tuple[str, str, str | None]:
    """(out_dir, tag, checkpoint path) for a trial. Every file name says _VALONLY_."""
    study = cfg.tune.study.name
    out_dir = f"{cfg.tune.paths.trial_json_dir}/{study}"
    if mode == "study":
        return out_dir, f"_VALONLY_t{number:03d}", f"{cfg.tune.paths.checkpoint_dir}/{study}/trial_{number:03d}.pt"
    return out_dir, f"_VALONLY_{mode}", None


def suggest(trial, cfg: DictConfig) -> dict:
    """lr, weight decay (log scale) and warmup epochs from tune.search."""
    space = cfg.tune.search
    return {"lr": trial.suggest_float("lr", float(space.lr.low), float(space.lr.high), log=bool(space.lr.log)),
            "weight_decay": trial.suggest_float("weight_decay", float(space.weight_decay.low),
                                                float(space.weight_decay.high), log=bool(space.weight_decay.log)),
            "warmup_epochs": trial.suggest_int("warmup_epochs", int(space.warmup_epochs.low),
                                               int(space.warmup_epochs.high))}


def make_objective(cfg: DictConfig, choices: dict, tracker: TuneTracker, parent_id: str | None = None,
                   epochs: int | None = None):
    """Objective for study / fixed / canary: train one trial, return its best val accuracy."""
    mode = cfg.tune.mode
    split_file = cfg.tune.data.split_file
    val_idx, split_sha = load_val_indices(split_file)

    def objective(trial) -> float:
        knobs = suggest(trial, cfg)
        out_dir, tag, checkpoint = trial_outputs(cfg, mode, trial.number)
        args = build_trial_args(cfg, out_dir=out_dir, tag=tag, save_checkpoint=checkpoint, epochs=epochs, **knobs)
        check_options(args)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        if checkpoint:
            Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
        trial_json = str((Path(out_dir) / f"{args.model}{args.tag}.json").resolve())
        print(f"[tune] trial {trial.number} started: {knobs}", flush=True)
        name = f"{cfg.tune.study.name}-t{trial.number:03d}" if mode == "study" else f"{cfg.tune.study.name}-{mode}"
        tags = {**run_tags(cfg, choices), "trial": str(trial.number), "trial_json": trial_json,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "unset"), "run_type": mode}
        tracker.start_run(name, tags, parent_id)
        tracker.log_params(vars(args))
        tracker.log_val_split(val_idx, str(Path(split_file).resolve()))
        state = new_state()
        status = "FAILED"
        try:
            info = _train_on_val(args, split_file, make_on_epoch(trial, tracker, state), mode)
            tracker.log_params({"params_count": info["params"], "gflops": info["gflops"],
                                "throughput_img_s": info["throughput_img_s"], "split_sha256": split_sha})
            status = "FINISHED"
            if state["pruned"]:
                tracker.set_tags({"pruned": "true", **({"diverged": "true"} if state["diverged"] else {})})
                remove_files(checkpoint, trial_json)
                print(f"[tune] trial {trial.number} pruned at epoch {state['epochs_seen']}"
                      f"{' (diverged: loss not finite)' if state['diverged'] else ''}", flush=True)
                raise optuna.TrialPruned()
            times = [h["epoch_time_s"] for h in info["history"]]
            results = {"best_val_acc": state["best"], "best_epoch": state["best_epoch"],
                       "final_val_acc": state["last"], "params": info["params"], "gflops": info["gflops"],
                       "mean_epoch_time_s": sum(times) / len(times), "mlflow_run_id": tracker.run_id,
                       "checkpoint_path": checkpoint, "trial_json": trial_json}
            if checkpoint:
                finish_checkpoint(checkpoint, {
                    "split_file": split_file, "split_sha256": split_sha,
                    "trained_on": "cifar100 train minus val_seed0 (45k)", "study": cfg.tune.study.name,
                    "trial": trial.number, "resolved_args": vars(args), "best_val_acc": state["best"],
                    "final_val_acc": state["last"]})
            for key, value in results.items():
                trial.set_user_attr(key, value)
            tracker.set_tags({"pruned": "false"})
            print(f"[tune] trial {trial.number} done: best val {state['best']:.2f} at epoch {state['best_epoch']}, "
                  f"final val {state['last']:.2f}", flush=True)
            return state["best"]
        finally:
            tracker.end_run(status)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return objective


# ---------------------------------------------------------------------------------------------------------------
# modes
# ---------------------------------------------------------------------------------------------------------------

def journal_storage(cfg: DictConfig) -> optuna.storages.JournalStorage:
    """The study's append-only journal file (default lock; /storage is local ext4)."""
    path = Path(cfg.tune.paths.optuna_dir) / f"{cfg.tune.study.name}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    return optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(str(path)))


def make_sampler_and_pruner(cfg: DictConfig) -> tuple:
    """TPE (multivariate, 5 random starts) and PatientPruner(MedianPruner)."""
    pruner_cfg = cfg.tune.study.pruner
    sampler = optuna.samplers.TPESampler(multivariate=True, n_startup_trials=5, seed=cfg.tune.study.sampler_seed)
    pruner = optuna.pruners.PatientPruner(
        optuna.pruners.MedianPruner(n_startup_trials=int(pruner_cfg.n_startup_trials),
                                    n_warmup_steps=int(pruner_cfg.n_warmup_steps)),
        patience=int(pruner_cfg.patience))
    return sampler, pruner


def study_attrs(cfg: DictConfig, choices: dict, commit: str, cfg_hash: str, versions: dict) -> dict:
    """User attrs written once when a study is created."""
    _, split_sha = load_val_indices(cfg.tune.data.split_file)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {"git_commit": commit, "versions": versions, "gpu_name": gpu, "host": socket.gethostname(),
            "split_file": cfg.tune.data.split_file, "split_sha256": split_sha, "config_hash": cfg_hash,
            "model_card": choices["model"], "epochs": int(cfg.epochs), "subset": int(cfg.subset),
            "search_space": OmegaConf.to_container(cfg.tune.search),
            "tags": OmegaConf.to_container(cfg.tune.tags), "created_at": datetime.datetime.now().isoformat(),
            "val_only_note": VAL_ONLY_NOTE}


def open_study(cfg: DictConfig, choices: dict, tracker: TuneTracker) -> optuna.Study:
    """Create or join the study; refuse a join with different code / versions / fixed settings."""
    sampler, pruner = make_sampler_and_pruner(cfg)
    study = optuna.create_study(study_name=cfg.tune.study.name, storage=journal_storage(cfg), sampler=sampler,
                                pruner=pruner, direction="maximize", load_if_exists=True)
    commit, cfg_hash, versions = git_commit(), config_hash(cfg), library_versions()
    if study.user_attrs:
        check_join(study, commit, cfg_hash, versions)
        return study
    for key, value in study_attrs(cfg, choices, commit, cfg_hash, versions).items():
        study.set_user_attr(key, value)
    fixed = {k: v for k, v in vars(base_args(cfg)).items() if k not in TUNE_KNOBS}
    parent_params = {**fixed, "search_space": json.dumps(OmegaConf.to_container(cfg.tune.search)),
                     "split_sha256": study.user_attrs["split_sha256"], "git_commit": commit}
    parent_id = tracker.create_parent(f"{cfg.tune.study.name}-parent",
                                      {**run_tags(cfg, choices), "run_type": "study"}, parent_params)
    if parent_id:
        study.set_user_attr("mlflow_parent_run_id", parent_id)
    if cfg.tune.study.enqueue_recipe and not study.trials:
        study.enqueue_trial(dict(RECIPE), skip_if_exists=True)
    return study


def run_study(cfg: DictConfig, choices: dict, tracker: TuneTracker) -> None:
    """mode=study: this worker runs tune.study.n_trials trials (one process per GPU, never n_jobs > 1)."""
    study = open_study(cfg, choices, tracker)
    callbacks = []
    if cfg.tune.study.max_total_trials:
        states = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
        callbacks.append(optuna.study.MaxTrialsCallback(int(cfg.tune.study.max_total_trials), states=states))
    objective = make_objective(cfg, choices, tracker, study.user_attrs.get("mlflow_parent_run_id"))
    study.optimize(objective, n_trials=int(cfg.tune.study.n_trials), gc_after_trial=True,
                   catch=(torch.cuda.OutOfMemoryError,), callbacks=callbacks)


def run_fixed(cfg: DictConfig, choices: dict, tracker: TuneTracker) -> list[float] | None:
    """mode=fixed / canary: the objective once with a FixedTrial holding the recipe values (or the card's)."""
    mode = cfg.tune.mode
    values = RECIPE if mode == "canary" else {k: cfg[k] for k in TUNE_KNOBS}
    epochs = int(cfg.tune.canary.epochs) if mode == "canary" else None
    trial = optuna.trial.FixedTrial(dict(values))
    try:
        make_objective(cfg, choices, tracker, None, epochs=epochs)(trial)
    except optuna.TrialPruned:
        print(f"[tune] {mode} run stopped early (loss not finite)", flush=True)
        return None
    out_dir, tag, _ = trial_outputs(cfg, mode, 0)
    history = json.loads((Path(out_dir) / f"{cfg.model}{tag}.json").read_text())["history"]
    return [h["val_acc"] for h in history]


def canary_verdict(values: list[float], reference, tolerance: float) -> tuple[bool, str]:
    """Compare a canary's per-epoch val acc with the stored reference."""
    if reference is None:
        return True, f"CANARY (no reference yet): epoch val acc {[round(v, 2) for v in values]}"
    diffs = [abs(v - r) for v, r in zip(values, reference)]
    if len(values) != len(reference) or max(diffs) > tolerance:
        return False, f"CANARY FAIL: {[round(v, 2) for v in values]} vs reference {list(reference)}"
    return True, f"CANARY OK: {[round(v, 2) for v in values]} vs reference {list(reference)} (max diff " \
                 f"{max(diffs):.2f})"


def run(cfg: DictConfig, choices: dict) -> int:
    """Checks, then the chosen mode. Returns the exit code."""
    startup_checks(cfg, choices)
    if cfg.tune.mode == "equivalence":
        _equivalence_run(cfg)
        return 0
    print(VAL_ONLY_BANNER, flush=True)
    tracker = TuneTracker(bool(cfg.tune.mlflow.enabled), cfg.tune.mlflow.experiment,
                          int(cfg.tune.mlflow.system_metrics_interval_s))
    tracker.setup()
    location = tracker.artifact_location()
    if location and str(Path.home() / "itertf") in location:
        raise Refusal(f"MLflow experiment {cfg.tune.mlflow.experiment} stores artifacts inside the repo ({location})")
    if cfg.tune.mode == "report":
        from src.tune_report import write_report
        write_report(cfg, journal_storage(cfg), tracker)
        return 0
    if cfg.tune.mode == "study":
        run_study(cfg, choices, tracker)
        return 0
    values = run_fixed(cfg, choices, tracker)
    if cfg.tune.mode == "canary" and values is not None:
        ok, message = canary_verdict(values, cfg.tune.canary.reference, float(cfg.tune.canary.tolerance_pt))
        print(message, flush=True)
        return 0 if ok else 1
    return 0


OmegaConf.register_new_resolver("pid", os.getpid, replace=True)


@hydra.main(version_base="1.3", config_path="../conf", config_name="tune")
def main(cfg: DictConfig) -> None:
    """Hydra entry point: refusals exit 2, a failed canary exits 1."""
    try:
        code = run(cfg, dict(HydraConfig.get().runtime.choices))
    except Refusal as refusal:
        print(f"[tune] REFUSED: {refusal}", file=sys.stderr, flush=True)
        sys.exit(2)
    if code:
        sys.exit(code)


if __name__ == "__main__":
    main()
