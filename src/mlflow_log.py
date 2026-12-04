"""Opt-in MLflow logging for `python -m src.train --mlflow`.

All MLflow code lives here. `mlflow` is imported inside `start_tracking`, only when the flag is on, so runs without
`--mlflow` never import it. Validation errors (bad tags, no tracking URI) stop the run before training; any error
inside MLflow itself only prints a warning, and training continues without logging.

Metric names are the keys of the results JSON (`test_acc` is the CIFAR-100 TEST set, see src/data.py; it is never
renamed to `val_acc`).
"""
import atexit
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

REQUIRED_TAGS = ("task", "wave", "purpose")
DEFAULT_EXPERIMENT = "itertf-tasks"
DEFAULT_ARTIFACT_ROOT = "/storage/INSLAB/Data/nrs3qy/itertf-runs/mlflow/artifacts"  # env ITERTF_MLFLOW_ARTIFACT_ROOT overrides
DEFAULT_SYSTEM_INTERVAL_S = 60

TASK_PATTERN = re.compile(r"^(T\d+|tooling)$")  # permanent task ID, or "tooling" for tooling smoke runs
SUMMARY_KEYS = ("final_test_acc", "best_test_acc", "final_val_acc", "best_val_acc", "final_ema_test_acc",
                "final_ema_val_acc", "teacher_test_acc", "teacher_val_acc")  # run_training metric_prefix
PER_LOOP_KEYS = ("per_loop_test_acc", "per_loop_val_acc")
HYDRA_RUN_DIR_ENV = "ITERTF_HYDRA_RUN_DIR"  # set by src.train_h; src.train never sets it
REPO_ROOT = Path(__file__).resolve().parents[1]


def warn(what: str, error: Exception) -> None:
    """Print the standard MLflow warning to stderr."""
    print(f"[mlflow] WARNING: {what}: {error!r}; training continues without MLflow", file=sys.stderr, flush=True)


def parse_tags(text: str) -> dict[str, str]:
    """Parse "key=value,key=value" into a dict; task, wave and purpose are required, extra keys are kept."""
    tags: dict[str, str] = {}
    for piece in text.split(","):
        if "=" not in piece:
            raise ValueError(f"--mlflow-tags: '{piece.strip()}' has no '=' (expected key=value)")
        key, value = (part.strip() for part in piece.split("=", 1))
        if not key or not value:
            raise ValueError(f"--mlflow-tags: empty key or value in '{piece.strip()}'")
        if key in tags:
            raise ValueError(f"--mlflow-tags: key '{key}' appears twice")
        tags[key] = value
    missing = [k for k in REQUIRED_TAGS if k not in tags]
    if missing:
        raise ValueError(f"--mlflow-tags: missing required tag(s) {missing} (need {', '.join(REQUIRED_TAGS)})")
    if not TASK_PATTERN.match(tags["task"]):
        raise ValueError(f"--mlflow-tags: task must be a task ID like T42 (or 'tooling'), got '{tags['task']}'")
    return tags


def epoch_metrics(rec: dict) -> dict[str, float]:
    """Every numeric value of an epoch record except `epoch` (the step), as float, names unchanged."""
    return {k: float(v) for k, v in rec.items()
            if k != "epoch" and isinstance(v, (int, float)) and not isinstance(v, bool)}


def launch_command() -> str:
    """The command that started this process, as `python -m <entry module> <args>`."""
    spec = getattr(sys.modules.get("__main__"), "__spec__", None)
    entry = spec.name if spec is not None and spec.name else sys.argv[0]
    return "python -m " + entry + " " + shlex.join(sys.argv[1:])


def git_output(*git_args: str) -> str | None:
    """stdout of a git command run in the repo root, or None if it fails."""
    try:
        done = subprocess.run(["git", *git_args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def run_tags(args, run_name: str, user_tags: dict[str, str]) -> dict[str, str]:
    """User tags plus git state, file paths, GPU and launch command."""
    commit = git_output("rev-parse", "HEAD")
    status = git_output("status", "--porcelain", "--untracked-files=no")
    checkpoint = getattr(args, "save_checkpoint", None)
    return {
        **user_tags,
        "git_commit": commit.strip() if commit else "unknown",
        "git_dirty": "unknown" if status is None else ("true" if status.strip() else "false"),
        "results_json": str((Path(args.out_dir) / f"{run_name}.json").resolve()),
        "checkpoint_path": str(Path(checkpoint).resolve()) if checkpoint else "none",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "unset"),
        "launch_command": launch_command(),
    }


def get_or_create_experiment(mlflow, name: str) -> str:
    """Experiment id for `name`; created with its artifact folder on /storage if it does not exist yet."""
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is not None:
        return experiment.experiment_id
    root = os.environ.get("ITERTF_MLFLOW_ARTIFACT_ROOT", DEFAULT_ARTIFACT_ROOT)
    try:
        return mlflow.create_experiment(name, artifact_location=f"{root}/{name}")
    except Exception:  # another job may have created it in the meantime
        experiment = mlflow.get_experiment_by_name(name)
        if experiment is None:
            raise
        return experiment.experiment_id


def log_hydra_provenance(mlflow) -> None:
    """For src.train_h runs: tag the Hydra run folder and attach its .hydra/ files (final config, overrides)."""
    run_dir = os.environ.get(HYDRA_RUN_DIR_ENV, "")
    if not run_dir:
        return
    mlflow.set_tag("hydra_run_dir", run_dir)
    hydra_files = Path(run_dir) / ".hydra"
    if hydra_files.is_dir():
        mlflow.log_artifacts(str(hydra_files), artifact_path="hydra")


class NullTracker:
    """Does nothing: used when --mlflow is off or MLflow failed to start."""

    def log_info(self, info: dict) -> None:
        """No-op."""

    def log_epoch(self, rec: dict) -> None:
        """No-op."""

    def finish(self, info: dict, json_path) -> None:
        """No-op."""

    def end_if_unfinished(self) -> None:
        """No-op."""


class Tracker(NullTracker):
    """Logs one training run to the active MLflow run; every method only warns on error."""

    def __init__(self, mlflow) -> None:
        self.mlflow = mlflow
        self.finished = False
        self.warned: set[str] = set()
        atexit.register(self.end_if_unfinished)

    def warn_once(self, method: str, error: Exception) -> None:
        """At most one warning per method name, so a broken store does not flood the log."""
        if method not in self.warned:
            self.warned.add(method)
            warn(f"{method} failed", error)

    def log_info(self, info: dict) -> None:
        """Model size and speed at step 0 (params_M = raw param count / 1e6)."""
        try:
            self.mlflow.log_metrics({"params_M": info["params"] / 1e6, "gflops": float(info["gflops"]),
                                     "throughput_img_s": float(info["throughput_img_s"])}, step=0)
        except Exception as e:
            self.warn_once("log_info", e)

    def log_epoch(self, rec: dict) -> None:
        """All numeric epoch values at step = epoch (1-based)."""
        try:
            self.mlflow.log_metrics(epoch_metrics(rec), step=int(rec["epoch"]))
        except Exception as e:
            self.warn_once("log_epoch", e)

    def finish(self, info: dict, json_path) -> None:
        """Final/best accuracy, per-loop curve (if any), the results JSON as artifact; run ends FINISHED.

        Logs whichever of the test_* / val_* summary keys `info` holds, under their own names."""
        try:
            last_epoch = int(info["history"][-1]["epoch"])
            summary = {key: float(info[key]) for key in SUMMARY_KEYS if key in info}
            self.mlflow.log_metrics(summary, step=last_epoch)
            for key in PER_LOOP_KEYS:
                for loop, acc in enumerate(info.get(key, []), 1):
                    self.mlflow.log_metric(key, float(acc), step=loop)
            self.mlflow.log_artifact(str(json_path))
        except Exception as e:
            self.warn_once("finish", e)
        try:
            self.mlflow.end_run(status="FINISHED")
            self.finished = True
        except Exception as e:
            self.warn_once("end_run", e)

    def end_if_unfinished(self) -> None:
        """atexit: a run that never reached `finish` (Python error) is marked FAILED, not left RUNNING."""
        if self.finished:
            return
        try:
            self.mlflow.end_run(status="FAILED")
            self.finished = True
        except Exception as e:
            self.warn_once("end_run (atexit)", e)


def validate(args) -> dict[str, str] | None:
    """Fail fast before training: returns the parsed tags, or None when --mlflow is off."""
    tags_text = getattr(args, "mlflow_tags", None)
    if not getattr(args, "mlflow", False):
        if tags_text:
            raise ValueError("--mlflow-tags needs --mlflow")
        return None
    if not tags_text:
        raise ValueError("--mlflow needs --mlflow-tags (task, wave, purpose required)")
    tags = parse_tags(tags_text)
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        raise ValueError("--mlflow needs MLFLOW_TRACKING_URI (set in ~/.bashrc; see Session 1 spec)")
    return tags


def start_tracking(args, run_name: str) -> NullTracker:
    """Start an MLflow run for this training job: a Tracker, or a NullTracker if the flag is off or MLflow fails."""
    user_tags = validate(args)
    if user_tags is None:
        return NullTracker()
    mlflow = None
    try:
        import mlflow
        mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
        experiment_id = get_or_create_experiment(mlflow, getattr(args, "mlflow_experiment", DEFAULT_EXPERIMENT))
        if "MLFLOW_SYSTEM_METRICS_SAMPLING_INTERVAL" not in os.environ:
            mlflow.set_system_metrics_sampling_interval(DEFAULT_SYSTEM_INTERVAL_S)
        mlflow.enable_system_metrics_logging()
        mlflow.start_run(experiment_id=experiment_id, run_name=(getattr(args, "mlflow_run_name", None) or run_name),
                         tags=run_tags(args, run_name, user_tags), log_system_metrics=True)
        mlflow.log_params({k: str(v) for k, v in vars(args).items()})
        log_hydra_provenance(mlflow)
        return Tracker(mlflow)
    except Exception as e:
        warn("could not start the MLflow run", e)
        try:
            if mlflow is not None and mlflow.active_run() is not None:
                mlflow.end_run(status="FAILED")
        except Exception:  # the store is already broken; the warning above says so
            pass
        return NullTracker()


# --- appending post-training analysis to the training run (Session 3 analysis scripts) ----------------------------

def find_training_run(mlflow, task: str, arm: str, seed: int = 0, experiment: str = DEFAULT_EXPERIMENT):
    """The one FINISHED hypothesis run with these tags and seed (found by tags, never by name). Raises LookupError
    when zero or several runs match, so the caller can stop that analysis and write a gotcha."""
    experiment_obj = mlflow.get_experiment_by_name(experiment)
    if experiment_obj is None:
        raise LookupError(f"no MLflow experiment {experiment!r}")
    runs = mlflow.search_runs(
        experiment_ids=[experiment_obj.experiment_id], output_format="list",
        filter_string=(f"tags.task = '{task}' and tags.arm = '{arm}' and tags.purpose = 'hypothesis' "
                       f"and params.seed = '{seed}' and attributes.status = 'FINISHED'"))
    if len(runs) != 1:
        raise LookupError(f"expected exactly one FINISHED hypothesis run for task={task} arm={arm} seed={seed}, "
                          f"found {len(runs)}")
    return runs[0]


def append_analysis(task: str, arm: str, per_loop: dict[str, dict[int, float]], single: dict[str, float],
                    artifacts: list, seed: int = 0, experiment: str = DEFAULT_EXPERIMENT) -> bool:
    """Log analysis numbers into the training run: per_loop[name] = {loop t: value} (step = t), single values at
    step 0, and artifact files. Results must already be on disk: any MLflow failure only warns. True if logged."""
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        print("[mlflow] WARNING: MLFLOW_TRACKING_URI is not set; analysis not appended", file=sys.stderr, flush=True)
        return False
    try:
        import mlflow
        mlflow.set_tracking_uri(uri)
        run = find_training_run(mlflow, task, arm, seed, experiment)
        with mlflow.start_run(run_id=run.info.run_id):
            for name, values in per_loop.items():
                for step, value in sorted(values.items()):
                    if value is not None:
                        mlflow.log_metric(name, float(value), step=int(step))
            mlflow.log_metrics({k: float(v) for k, v in single.items() if v is not None})
            for path in artifacts:
                mlflow.log_artifact(str(path), artifact_path="analysis")
        return True
    except Exception as e:  # noqa: BLE001 - analysis files are already written; MLflow is a copy
        print(f"[mlflow] WARNING: appending {task}-{arm} analysis failed: {e!r}", file=sys.stderr, flush=True)
        return False
