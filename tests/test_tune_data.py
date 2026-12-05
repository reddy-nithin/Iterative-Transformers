"""Tests for src/tune_data.py: the fixed 45k / 5k split of the CIFAR-100 TRAIN set (Session 4, spec 11.1)."""
import hashlib
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from timm.data import create_transform, resolve_data_config

import src.tune_data as td
from src.models import build

REPO = Path(__file__).resolve().parents[1]
SPLIT = REPO / "splits" / "val_seed0.json"
SPLIT_SHA256 = "88de34d0b30f70684b3ad650d468f140352c22ef243f3c81aa74d4282a2bebc5"  # printed by make_val_split (S1)
DATA = REPO / "data"
CARD_ARGS = {  # model + kwargs flags of Session 2's model cards
    "2p10": {"model": "unroll", "unique_blocks": 3},
    "3p4": {"model": "unroll", "unique_blocks": 4, "body_loops": 4},
    "2p4": {"model": "unroll", "unique_blocks": 3, "body_loops": 4},
    "12blk": {"model": "baseline"},
}


class FakeCifar:
    """50,000 lazily made 32x32 RGB images, label = index % 100, settable transform (like timm's dataset)."""

    def __init__(self):
        self.transform = None

    def __len__(self) -> int:
        return 50000

    def __getitem__(self, index: int):
        image = Image.fromarray(np.full((32, 32, 3), index % 256, dtype=np.uint8))
        return (self.transform(image) if self.transform else image), index % 100


@pytest.fixture
def fake_data(monkeypatch):
    """Replace create_dataset in src.tune_data with a recording fake; returns the list of (args, kwargs, object)."""
    calls = []

    def fake_create_dataset(*args, **kwargs):
        dataset = FakeCifar()
        calls.append((args, kwargs, dataset))
        return dataset

    monkeypatch.setattr(td, "create_dataset", fake_create_dataset)
    return calls


def write_split(path: Path, indices, split="train", n_val=None, n_total=50000) -> str:
    """A split file in the S1 format."""
    path.write_text(json.dumps({"split": split, "n_val": len(indices) if n_val is None else n_val,
                                "n_total": n_total, "indices": list(indices)}))
    return str(path)


def data_cfg() -> dict:
    """The 2p10 data config (pretrained=False build)."""
    return dict(resolve_data_config({}, model=build("unroll", pretrained=False, unique_blocks=3)))


# 1 ---------------------------------------------------------------------------------------------------------------
def test_load_val_indices_real_file():
    indices, sha = td.load_val_indices(str(SPLIT))
    assert len(indices) == 5000 and len(set(indices)) == 5000
    assert indices == sorted(indices) and 0 <= indices[0] and indices[-1] < 50000
    assert sha == hashlib.sha256(SPLIT.read_bytes()).hexdigest()


@pytest.mark.parametrize("indices, kwargs, why", [
    ([1, 1, 2], {}, "duplicates"),
    ([0, 50000], {}, "out of range"),
    ([-1, 5], {}, "negative"),
    ([1, 2, 3], {"n_val": 4}, "wrong count"),
    ([1, 2, 3], {"split": "validation"}, "wrong split"),
])
def test_load_val_indices_rejects(tmp_path, indices, kwargs, why):
    path = write_split(tmp_path / "s.json", indices, **kwargs)
    with pytest.raises(ValueError):
        td.load_val_indices(path)


# 2, 3, 5 ---------------------------------------------------------------------------------------------------------
def test_disjoint_sizes_marks_and_train_only(fake_data):
    train, val = td.make_tune_loaders(data_cfg(), num_workers=0, split_file=str(SPLIT))
    train_idx, val_idx = set(train.dataset.indices), set(val.dataset.indices)
    assert len(train_idx) == 45000 and len(val_idx) == 5000
    assert not train_idx & val_idx and train_idx | val_idx == set(range(50000))
    assert [kwargs["split"] for _, kwargs, _ in fake_data] == ["train", "train"]
    assert train.dataset.itertf_role == "tune_train" and val.dataset.itertf_role == "tune_val"
    assert train.dataset.split_sha256 == val.dataset.split_sha256 == SPLIT_SHA256


def test_deterministic_and_subset_disjoint(fake_data):
    first = td.make_tune_loaders(data_cfg(), num_workers=0, split_file=str(SPLIT))
    second = td.make_tune_loaders(data_cfg(), num_workers=0, split_file=str(SPLIT))
    assert first[0].dataset.indices == second[0].dataset.indices
    assert first[1].dataset.indices == second[1].dataset.indices
    a = td.make_tune_loaders(data_cfg(), num_workers=0, split_file=str(SPLIT), subset=64, seed=0)
    b = td.make_tune_loaders(data_cfg(), num_workers=0, split_file=str(SPLIT), subset=64, seed=0)
    assert a[0].dataset.indices == b[0].dataset.indices and a[1].dataset.indices == b[1].dataset.indices
    assert len(a[0].dataset.indices) == len(a[1].dataset.indices) == 64
    assert not set(a[0].dataset.indices) & set(a[1].dataset.indices)
    assert set(a[1].dataset.indices) <= set(first[1].dataset.indices)


def test_loader_settings(fake_data):
    train, val = td.make_tune_loaders(data_cfg(), batch_size=32, num_workers=0, split_file=str(SPLIT))
    assert train.drop_last and not val.drop_last and train.batch_size == val.batch_size == 32
    assert type(train.sampler).__name__ == "RandomSampler" and type(val.sampler).__name__ == "SequentialSampler"


# 4 ---------------------------------------------------------------------------------------------------------------
def test_transforms_separate_objects(fake_data):
    cfg = data_cfg()
    train, val = td.make_tune_loaders(cfg, num_workers=0, split_file=str(SPLIT))
    assert val.dataset.dataset is not train.dataset.dataset
    val_repr = repr(val.dataset.dataset.transform)
    assert val_repr == repr(create_transform(**cfg, is_training=False))
    assert "RandomResizedCrop" not in val_repr and "RandomHorizontalFlip" not in val_repr
    assert "RandomResizedCrop" in repr(train.dataset.dataset.transform)


# 6 ---------------------------------------------------------------------------------------------------------------
def test_split_file_is_pinned():
    assert hashlib.sha256(SPLIT.read_bytes()).hexdigest() == SPLIT_SHA256


# 7 ---------------------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not (DATA / "cifar-100-python").exists(), reason="needs the real CIFAR-100 in data/")
def test_stratified_50_per_class():
    from torchvision.datasets import CIFAR100
    targets = np.array(CIFAR100(root=str(DATA), train=True, download=False).targets)
    indices, _ = td.load_val_indices(str(SPLIT))
    counts = np.bincount(targets[indices], minlength=100)
    assert counts.min() == counts.max() == 50


# 8 ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("card", sorted(CARD_ARGS))
def test_data_config_matches_make_loaders(card):
    flags = CARD_ARGS[card]
    args = Namespace(**{"unique_blocks": 3, "body_loops": None, **flags})
    model = build(flags["model"], pretrained=False, **td.model_kwargs(args))
    assert td.tune_data_config(args) == dict(resolve_data_config({}, model=model))


# 9 ---------------------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not (DATA / "cifar-100-python").exists(), reason="needs the real CIFAR-100 in data/")
def test_real_data_sizes():
    train, val = td.make_tune_loaders(data_cfg(), root=str(DATA), num_workers=0, split_file=str(SPLIT))
    assert len(train.dataset) == 45000 and len(val.dataset) == 5000
    _, label = val.dataset[0]
    assert 0 <= label < 100
