"""Shared helpers for the Session 4 tune tests (not a test file itself)."""
import numpy as np
from hydra import compose, initialize
from omegaconf import DictConfig, open_dict
from PIL import Image

import src.tune  # noqa: F401 - registers the ${pid:} resolver used by conf/tune.yaml

TAGS = ["tune.study.name=unit_study", "tune.tags.task=tooling", "tune.tags.wave=s4", "tune.tags.purpose=smoke"]


class FakeCifar:
    """50,000 lazily made 32x32 RGB images, label = index % 100, settable transform (like timm's dataset)."""

    def __init__(self):
        self.transform = None

    def __len__(self) -> int:
        return 50000

    def __getitem__(self, index: int):
        image = Image.fromarray(np.full((32, 32, 3), (index * 7) % 256, dtype=np.uint8))
        return (self.transform(image) if self.transform else image), index % 100


def install_fake_data(monkeypatch) -> list:
    """Replace src.tune_data.create_dataset with a recording fake; returns the list of recorded split names."""
    splits = []

    def fake_create_dataset(*args, **kwargs):
        splits.append(kwargs.get("split"))
        return FakeCifar()

    monkeypatch.setattr("src.tune_data.create_dataset", fake_create_dataset)
    return splits


def compose_tune(overrides: list[str], tags: bool = True) -> tuple[DictConfig, dict]:
    """(cfg without the hydra key, the card choices) for conf/tune.yaml with these overrides."""
    with initialize(version_base="1.3", config_path="../conf"):
        cfg = compose("tune", overrides=(TAGS if tags else []) + overrides, return_hydra_config=True)
    choices = dict(cfg.hydra.runtime.choices)
    with open_dict(cfg):
        del cfg["hydra"]
    return cfg, choices
