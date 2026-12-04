"""Tests for src.train_h: a Hydra card gives exactly the Namespace of the matching src.train command."""
import subprocess
import sys
from pathlib import Path

import pytest
from hydra import compose, initialize
from omegaconf import OmegaConf

from src.train import build_parser, parse_args
from src.train_h import MLFLOW_KEYS, cfg_to_args

REPO = Path(__file__).resolve().parents[1]
CONF = REPO / "conf"
GROUPS = ("model", "recipe", "loss")
RUN_KEYS = ("seed", "out_dir", "tag", "save_checkpoint", "subset", "num_workers", "data_root")
T11D = ["--epochs", "30", "--lr", "5e-4", "--weight-decay", "0.05", "--warmup-epochs", "1", "--batch-size", "128"]


def compose_card(overrides: list[str]):
    """The final config for these overrides (Compose API; the with-block resets Hydra afterwards)."""
    with initialize(version_base="1.3", config_path="../conf"):
        return compose("train", overrides=overrides)


# --- (c) card equals command, key by key ----------------------------------------------------------------------

@pytest.mark.parametrize("card, flags", [
    ("2p10", ["--model", "unroll", "--unique-blocks", "3"]),
    ("3p4", ["--model", "unroll", "--unique-blocks", "4", "--body-loops", "4"]),
    ("2p4", ["--model", "unroll", "--unique-blocks", "3", "--body-loops", "4"]),
    ("12blk", ["--model", "baseline"]),
])
def test_card_equals_command(card, flags):
    got = vars(cfg_to_args(compose_card([f"model={card}"])))
    expected = vars(parse_args(flags + T11D))
    assert got.keys() == expected.keys()
    for key, value in expected.items():
        assert got[key] == value, key
        assert type(got[key]) is type(value), key


def test_default_card_is_2p10():
    assert vars(cfg_to_args(compose_card([]))) == vars(cfg_to_args(compose_card(["model=2p10"])))


# --- run keys match the parser defaults ---------------------------------------------------------------------------

def test_run_keys_match_parser_defaults():
    card = OmegaConf.load(CONF / "train.yaml")
    defaults = vars(build_parser().parse_args(["--model", "unroll"]))
    for key in RUN_KEYS:
        assert card[key] == defaults[key], key
    for key in ("enabled", "experiment", "run_name"):
        assert card.mlflow[key] == defaults[MLFLOW_KEYS[key]], key


# --- overrides land -----------------------------------------------------------------------------------------------

def test_overrides_land():
    args = cfg_to_args(compose_card(["epochs=1", "subset=512", "+body_loops=6", "mlflow.tags.task=T43",
                                     "mlflow.enabled=true"]))
    assert (args.epochs, args.subset, args.body_loops) == (1, 512, 6)
    assert args.mlflow is True
    assert args.mlflow_tags == "task=T43"


# --- errors and mapping (small hand-made cards) -------------------------------------------------------------------

def card(**keys):
    """A minimal card: model plus the given keys."""
    return OmegaConf.create({"model": "unroll", **keys})


@pytest.mark.parametrize("bad", [
    {"not_a_flag": 1},                              # unknown top-level key
    {"mlflow": {"colour": "red"}},                  # unknown mlflow.<key>
    {"recipe": {"epochs": 1}},                      # nested block other than mlflow
    {"lr": None},                                   # null where the default is not None
])
def test_bad_cards_raise(bad):
    with pytest.raises(ValueError):
        cfg_to_args(card(**bad))


def test_mapping_of_values():
    args = cfg_to_args(card(body_init_range=[3, 11], inject=False, random_loops=True,
                            mlflow={"enabled": True, "run_name": "x",
                                    "tags": {"task": "T0", "wave": 0, "purpose": "smoke", "arm": None}}))
    assert args.body_init_range == [3, 11]
    assert args.inject is False and args.random_loops is True
    assert args.mlflow_tags == "task=T0,wave=0,purpose=smoke"
    assert args.mlflow_run_name == "x"


def test_all_null_tags_give_none():
    args = cfg_to_args(card(mlflow={"tags": {"task": None, "wave": None}}))
    assert args.mlflow_tags is None


# --- backward compatibility of src.train.parse_args ---------------------------------------------------------------

def test_parse_args_still_reads_sys_argv(monkeypatch):
    monkeypatch.setattr("sys.argv", ["train.py", "--model", "unroll", "--unique-blocks", "3"])
    args = parse_args()
    assert (args.model, args.unique_blocks, args.epochs) == ("unroll", 3, 10)


# --- no key in two places -----------------------------------------------------------------------------------------

def test_no_key_in_two_places():
    group_keys = {}
    for group in GROUPS:
        keys = set()
        for path in sorted((CONF / group).glob("*.yaml")):
            assert path.read_text().splitlines()[0] == "# @package _global_", path
            keys |= set(OmegaConf.load(path).keys())
        group_keys[group] = keys
    for i, first in enumerate(GROUPS):
        for second in GROUPS[i + 1:]:
            assert not group_keys[first] & group_keys[second], (first, second)
    main = OmegaConf.load(CONF / "train.yaml")
    owned = set().union(*group_keys.values())
    assert not owned & set(main.keys())
    assert main.defaults[-1] == "_self_"


# --- importing the loop does not import mlflow --------------------------------------------------------------------

def test_train_core_import_does_not_import_mlflow():
    done = subprocess.run([sys.executable, "-c", "import sys, src.train_core; assert 'mlflow' not in sys.modules"],
                          cwd=REPO)
    assert done.returncode == 0
