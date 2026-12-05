"""The guard that keeps tune code away from the CIFAR-100 test set, plus the start-up refusals (spec 7 and 11.3)."""
import ast
import subprocess
from pathlib import Path

import optuna
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import src.train_core
import src.tune as tune
from tests.tune_support import compose_tune

REPO = Path(__file__).resolve().parents[1]
TUNE_SRC, DATA_SRC = REPO / "src" / "tune.py", REPO / "src" / "tune_data.py"


def tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text())


def string_constants(node: ast.AST) -> list[str]:
    return [n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def names_and_attributes(node: ast.AST) -> set[str]:
    found = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            found.add(n.id)
        elif isinstance(n, ast.Attribute):
            found.add(n.attr)
        elif isinstance(n, ast.alias):
            found.update({n.name, n.asname or n.name})
    return found


def imported_modules(node: ast.AST) -> set[str]:
    modules = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Import):
            modules.update(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            modules.add(n.module or "")
    return modules


def functions(module: ast.Module) -> dict[str, ast.FunctionDef]:
    return {n.name: n for n in ast.walk(module) if isinstance(n, ast.FunctionDef)}


def calls_to(node: ast.AST, name: str) -> list[ast.Call]:
    return [n for n in ast.walk(node) if isinstance(n, ast.Call)
            and ((isinstance(n.func, ast.Name) and n.func.id == name)
                 or (isinstance(n.func, ast.Attribute) and n.func.attr == name))]


def enclosing_function(module: ast.Module, target: ast.AST) -> str | None:
    for fn in functions(module).values():
        if any(n is target for n in ast.walk(fn)):
            return fn.name
    return None


# ---- layer 1: the source ----------------------------------------------------------------------------------------
def test_tune_data_source():
    module = tree(DATA_SRC)
    assert not {"validation", "test"} & set(string_constants(module))
    assert "make_loaders" not in names_and_attributes(module)
    assert not {m for m in imported_modules(module) if m == "src.data" or m.startswith("torchvision.datasets")}


def test_tune_source_names_and_strings():
    module = tree(TUNE_SRC)
    assert "src.data" not in imported_modules(module)
    assert "make_loaders" not in names_and_attributes(module)
    assert "validation" not in string_constants(module)
    allowed = functions(module)["_forbid_default_loaders"]
    for node in ast.walk(module):
        if isinstance(node, ast.Constant) and node.value == "make_loaders":
            assert enclosing_function(module, node) == allowed.name
    assert not [s for s in string_constants(module) if s.startswith("test_")]  # path A


def test_one_run_training_call_with_explicit_keywords():
    module = tree(TUNE_SRC)
    calls = calls_to(module, "run_training")
    assert len(calls) == 1
    call, train = calls[0], functions(module)["_train"]
    assert enclosing_function(module, call) == "_train"
    params = {a.arg for a in train.args.args}
    keywords = {k.arg: k.value for k in call.keywords}
    assert None not in keywords, "no **kwargs splat"
    for key in ("loaders", "on_epoch"):
        assert isinstance(keywords[key], ast.Name) and keywords[key].id in params


def test_train_callers_and_none_loaders():
    module = tree(TUNE_SRC)
    callers = sorted(enclosing_function(module, c) for c in calls_to(module, "_train"))
    assert callers == ["_equivalence_run", "_train_on_val"]
    for call in calls_to(module, "_train"):
        loaders = call.args[1] if len(call.args) > 1 else next(k.value for k in call.keywords if k.arg == "loaders")
        is_none = isinstance(loaders, ast.Constant) and loaders.value is None
        assert is_none == (enclosing_function(module, call) == "_equivalence_run")
    eq_calls = calls_to(module, "_equivalence_run")
    assert len(eq_calls) == 1
    parents = [n for n in ast.walk(module) if isinstance(n, ast.If) and any(c is eq_calls[0] for c in ast.walk(n))]
    assert any(ast.unparse(p.test) == "cfg.tune.mode == 'equivalence'" for p in parents)


# ---- layer 2/3: run time ----------------------------------------------------------------------------------------
def tiny_loaders():
    data = TensorDataset(torch.zeros(4, 3, 8, 8), torch.zeros(4, dtype=torch.long))
    return DataLoader(data), DataLoader(data)


def test_unmarked_or_missing_loaders_refused():
    args = tune.build_trial_args(compose_tune([])[0], lr=5.0e-4, weight_decay=0.05, warmup_epochs=1, out_dir="x",
                                 tag="_t", save_checkpoint=None)
    with pytest.raises(RuntimeError, match="src.tune_data"):
        tune._train(args, tiny_loaders(), None, "study", "sha")
    with pytest.raises(RuntimeError, match="TEST set"):
        tune._train(args, None, None, "study", None)


def test_forbid_default_loaders_patches_and_restores():
    original = src.train_core.make_loaders
    with tune._forbid_default_loaders():
        with pytest.raises(RuntimeError, match="TEST set"):
            src.train_core.make_loaders(None)
    assert src.train_core.make_loaders is original


# ---- start-up refusals ------------------------------------------------------------------------------------------
@pytest.fixture
def git_repo(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "f.txt").write_text("a")
    subprocess.run(["git", "-C", str(tmp_path), "add", "f.txt"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"],
                   check=True)
    return tmp_path


def test_dirty_tree(git_repo):
    assert tune.dirty_tracked_files(str(git_repo)) == []
    (git_repo / "new.txt").write_text("untracked")
    assert tune.dirty_tracked_files(str(git_repo)) == []
    (git_repo / "f.txt").write_text("changed")
    assert tune.dirty_tracked_files(str(git_repo)) == ["f.txt"]


@pytest.mark.parametrize("overrides, message", [
    (["tune.study.name=T46_x", "tune.tags.task=T45"], "starts with T46"),
    (["tune.study.name=ab"], "must match"),
    (["tune.tags.purpose=hypothesis"], "purpose"),
    (["tune.tags.task=T4x"], "tooling"),
    (["tune.tags.purpose=study", "subset=64"], "subset > 0"),
    (["gate=literal"], "gate"),
    (["tune.mode=equivalence", "subset=0"], "equivalence"),
    (["tune.mode=equivalence", "subset=4096"], "equivalence"),
    (["tune.mode=equivalence", "subset=256", "epochs=3"], "equivalence"),
    (["tune.mode=canary", "model=3p4"], "canary"),
])
def test_startup_refusals(monkeypatch, overrides, message):
    monkeypatch.setattr(tune, "dirty_tracked_files", lambda repo=".": [])
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:////tmp/unused.db")
    cfg, choices = compose_tune(overrides)
    with pytest.raises(tune.Refusal, match=message):
        tune.startup_checks(cfg, choices, repo=str(REPO))


def test_missing_name_refused(monkeypatch):
    monkeypatch.setattr(tune, "dirty_tracked_files", lambda repo=".": [])
    cfg, choices = compose_tune([], tags=False)
    with pytest.raises(tune.Refusal, match="tune.study.name"):
        tune.startup_checks(cfg, choices, repo=str(REPO))


def test_dirty_tree_refused(monkeypatch):
    monkeypatch.setattr(tune, "dirty_tracked_files", lambda repo=".": ["src/x.py"])
    cfg, choices = compose_tune([])
    with pytest.raises(tune.Refusal, match="commit first"):
        tune.startup_checks(cfg, choices, repo=str(REPO))


def test_join_refused_on_changed_commit_or_config(tmp_path):
    storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(str(tmp_path / "j.log")))
    study = optuna.create_study(study_name="join_test", storage=storage, direction="maximize")
    for key, value in {"git_commit": "aaa", "config_hash": "h1", "versions": {"torch": "1"}}.items():
        study.set_user_attr(key, value)
    tune.check_join(study, "aaa", "h1", {"torch": "1"})
    with pytest.raises(tune.Refusal, match="git_commit"):
        tune.check_join(study, "bbb", "h1", {"torch": "1"})
    with pytest.raises(tune.Refusal, match="config_hash"):
        tune.check_join(study, "aaa", "h2", {"torch": "1"})


def test_config_hash_ignores_per_worker_settings_only():
    base = tune.config_hash(compose_tune([])[0])
    assert tune.config_hash(compose_tune(["tune.study.n_trials=7", "tune.study.sampler_seed=3", "lr=1.0e-3"])[0]) == base
    assert tune.config_hash(compose_tune(["epochs=10"])[0]) != base


def test_other_loss_or_recipe_card_refused():
    cfg, choices = compose_tune([])
    for group, other in (("loss", "every_loop"), ("recipe", "other")):
        with pytest.raises(tune.Refusal, match=group):
            tune.check_cards(cfg, {**choices, group: other})
    with pytest.raises(tune.Refusal, match="readout_loss"):
        tune.check_cards(compose_tune(["readout_loss=every_loop"])[0], choices)
