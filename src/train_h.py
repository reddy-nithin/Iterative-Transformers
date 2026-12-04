"""Hydra entry point: python -m src.train_h model=3p4 epochs=1. Cards live in conf/ (see conf/README.md).

Same training as src.train: the card becomes the same argparse Namespace, then run_training()."""
import argparse
import os

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from src.mlflow_log import HYDRA_RUN_DIR_ENV
from src.train import build_parser, check_options, parse_args
from src.train_core import run_training


MLFLOW_KEYS = {"enabled": "mlflow", "tags": "mlflow_tags", "experiment": "mlflow_experiment",
               "run_name": "mlflow_run_name"}  # card key under mlflow: -> argparse dest


def tags_string(tags: dict | None) -> str | None:
    """mlflow.tags mapping -> Session 1's "k=v,k=v" string; null entries are dropped; all null -> None."""
    if not tags:
        return None
    pairs = [f"{k}={v}" for k, v in tags.items() if v is not None]
    return ",".join(pairs) or None


def flatten_card(cfg: DictConfig) -> dict:
    """Card -> {argparse dest: value}. Group cards are '# @package _global_', so training keys are already top level;
    only the mlflow block is mapped, by name (MLFLOW_KEYS)."""
    raw = OmegaConf.to_container(cfg, resolve=True)
    flat: dict = {}
    for key, value in raw.items():
        if key == "mlflow":
            for k, v in value.items():
                if k not in MLFLOW_KEYS:
                    raise ValueError(f"unknown card key mlflow.{k} (known: {sorted(MLFLOW_KEYS)})")
                flat[MLFLOW_KEYS[k]] = tags_string(v) if k == "tags" else v
        elif isinstance(value, dict):
            raise ValueError(f"card key {key!r} is a nested block; training keys must be top level "
                             f"(group cards need '# @package _global_')")
        else:
            flat[key] = value
    return flat


def card_to_argv(flat: dict, parser: argparse.ArgumentParser) -> list[str]:
    """The src.train command-line flags that say the same thing as the card."""
    actions = {a.dest: a for a in parser._actions if a.option_strings}
    argv: list[str] = []
    for dest, value in flat.items():
        action = actions.get(dest)
        if action is None:
            raise ValueError(f"card key {dest!r} is not a src.train flag (see python -m src.train --help)")
        flag = max(action.option_strings, key=len)
        if isinstance(action, argparse._StoreTrueAction):
            if not isinstance(value, bool):
                raise ValueError(f"{dest} must be true or false, got {value!r}")
            if value:
                argv.append(flag)
        elif value is None:
            if action.default is not None:
                raise ValueError(f"{dest}: null is only allowed when the src.train default is None "
                                 f"(default is {action.default!r})")
        elif isinstance(action.nargs, int):
            if not isinstance(value, list) or len(value) != action.nargs:
                raise ValueError(f"{dest} needs a list of {action.nargs} values, got {value!r}")
            argv += [flag, *(str(v) for v in value)]
        else:
            argv.append(f"{flag}={value}")
    return argv


def cfg_to_args(cfg: DictConfig) -> argparse.Namespace:
    """The Namespace src.train.parse_args gives for the equivalent flags. Defaults come from the parser itself."""
    return parse_args(card_to_argv(flatten_card(cfg), build_parser()))


@hydra.main(version_base="1.3", config_path="../conf", config_name="train")
def main(cfg: DictConfig) -> None:
    """Turn the card into src.train's Namespace, check it, record the Hydra run folder, train."""
    args = cfg_to_args(cfg)
    check_options(args)
    run_dir = HydraConfig.get().runtime.output_dir
    os.environ[HYDRA_RUN_DIR_ENV] = run_dir
    print(f"[train_h] hydra run dir: {run_dir}", flush=True)
    run_training(args)


if __name__ == "__main__":
    main()
