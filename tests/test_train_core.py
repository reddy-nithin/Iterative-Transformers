"""Tests for src.train_core.run_training: loaders, on_epoch (order, early stop, copy), args untouched, metric_prefix.

Runs on whatever device is visible (launch pytest with CUDA_VISIBLE_DEVICES=<gpu> for speed); data is 8 random images.
"""
import json

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.train import parse_args
from src.train_core import run_training


def make_args(tmp_path, *extra: str):
    """A 2+2 unroll model, 2 epochs, checkpoint every epoch, outputs in tmp_path."""
    return parse_args(["--model", "unroll", "--unique-blocks", "3", "--body-loops", "2", "--epochs", "2",
                       "--out-dir", str(tmp_path), "--num-workers", "0", "--save-checkpoint", str(tmp_path / "ck.pt"),
                       *extra])


@pytest.fixture
def loaders():
    """Two tiny loaders over 8 random 224x224 images with CIFAR-100 labels."""
    generator = torch.Generator().manual_seed(0)
    data = TensorDataset(torch.randn(8, 3, 224, 224, generator=generator), torch.randint(0, 100, (8,), generator=generator))
    return DataLoader(data, batch_size=4), DataLoader(data, batch_size=4)


@pytest.fixture(autouse=True)
def fast_and_no_real_data(monkeypatch):
    """Skip the slow throughput timing; make sure make_loaders is never called when loaders are given."""
    def no_real_data(*args, **kwargs):
        raise AssertionError("make_loaders must not be called when loaders= is given")

    monkeypatch.setattr("src.train_core.measure_throughput", lambda model, device: 0.0)
    monkeypatch.setattr("src.train_core.make_loaders", no_real_data)


def results_json(tmp_path) -> dict:
    return json.loads((tmp_path / "unroll.json").read_text())


def all_keys(obj) -> set[str]:
    """Every dict key anywhere inside obj (recursive)."""
    if isinstance(obj, dict):
        return set(obj) | set().union(*(all_keys(v) for v in obj.values()))
    if isinstance(obj, list):
        return set().union(*(all_keys(v) for v in obj)) if obj else set()
    return set()


def test_full_run_without_stop(tmp_path, loaders):
    info = run_training(make_args(tmp_path), loaders=loaders, on_epoch=lambda rec: None)
    assert len(info["history"]) == 2
    assert "stopped_early_at_epoch" not in info
    assert results_json(tmp_path) == info


def test_json_and_checkpoint_written_before_on_epoch(tmp_path, loaders):
    seen = []

    def check(rec):
        on_disk = results_json(tmp_path)
        checkpoint = torch.load(tmp_path / "ck.pt", map_location="cpu", weights_only=False)
        seen.append(rec["epoch"])
        assert on_disk["history"][-1]["epoch"] == rec["epoch"]
        assert checkpoint["epoch"] == rec["epoch"]

    run_training(make_args(tmp_path), loaders=loaders, on_epoch=check)
    assert seen == [1, 2]


def test_early_stop_returns_normally(tmp_path, loaders):
    info = run_training(make_args(tmp_path), loaders=loaders, on_epoch=lambda rec: True)
    assert len(info["history"]) == 1
    assert info["stopped_early_at_epoch"] == 1
    assert results_json(tmp_path)["stopped_early_at_epoch"] == 1


def test_on_epoch_gets_a_copy(tmp_path, loaders):
    def scribble(rec):
        rec["test_acc"] = -1.0
        rec["extra"] = "x"

    info = run_training(make_args(tmp_path), loaders=loaders, on_epoch=scribble)
    assert all(h["test_acc"] >= 0 and "extra" not in h for h in info["history"])


def test_args_unchanged(tmp_path, loaders):
    args = make_args(tmp_path)
    before = dict(vars(args))
    run_training(args, loaders=loaders)
    assert vars(args) == before


def test_default_prefix_keeps_test_names(tmp_path, loaders):
    info = run_training(make_args(tmp_path), loaders=loaders)
    assert {"test_loss", "test_acc"} <= set(info["history"][0])
    assert {"final_test_acc", "best_test_acc"} <= set(info)
    assert "test_acc" in torch.load(tmp_path / "ck.pt", map_location="cpu", weights_only=False)
    assert not any(k.startswith("val_") for k in all_keys(info))


def test_val_prefix_has_no_test_keys(tmp_path, loaders):
    info = run_training(make_args(tmp_path, "--readout-loss", "every_loop"), loaders=loaders, metric_prefix="val")
    assert {"val_loss", "val_acc"} <= set(info["history"][0])
    assert {"final_val_acc", "best_val_acc", "per_loop_val_acc"} <= set(info)
    checkpoint = torch.load(tmp_path / "ck.pt", map_location="cpu", weights_only=False)
    assert "val_acc" in checkpoint
    for keys in (all_keys(info), all_keys(results_json(tmp_path)), set(checkpoint)):
        assert not any("test_" in k for k in keys), keys


def test_unknown_prefix_raises(tmp_path, loaders):
    with pytest.raises(ValueError, match="metric_prefix"):
        run_training(make_args(tmp_path), loaders=loaders, metric_prefix="foo")
