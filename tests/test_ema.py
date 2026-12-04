"""EMA (--ema-decay, src.ema): off = as before, on = evaluation only, and a looped block is averaged once per step.

The run_training checks use 8 random images (launch with CUDA_VISIBLE_DEVICES=<gpu> for speed).
"""
import json

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.ema import SharedSafeEma, make_ema
from src.train import parse_args
from src.train_core import run_training

TIMING_KEYS = ("throughput_img_s", "epoch_time_s")


def without_timing(obj):
    """obj with every timing field removed (recursive)."""
    if isinstance(obj, dict):
        return {k: without_timing(v) for k, v in obj.items() if k not in TIMING_KEYS}
    if isinstance(obj, list):
        return [without_timing(v) for v in obj]
    return obj


@pytest.fixture
def loaders():
    """Two tiny loaders over 8 random 224x224 images with CIFAR-100 labels (shuffled train loader)."""
    generator = torch.Generator().manual_seed(0)
    data = TensorDataset(torch.randn(8, 3, 224, 224, generator=generator), torch.randint(0, 100, (8,), generator=generator))
    return DataLoader(data, batch_size=4, shuffle=True), DataLoader(data, batch_size=4)


@pytest.fixture(autouse=True)
def no_throughput(monkeypatch):
    monkeypatch.setattr("src.train_core.measure_throughput", lambda model, device: 0.0)


def run(tmp_path, loaders, *extra: str) -> dict:
    """A 2+2 unroll model, 2 epochs; returns the results JSON."""
    args = parse_args(["--model", "unroll", "--unique-blocks", "3", "--body-loops", "2", "--epochs", "2",
                       "--out-dir", str(tmp_path), "--num-workers", "0", *extra])
    run_training(args, loaders=loaders)
    return json.loads((tmp_path / "unroll.json").read_text())


def test_decay_zero_is_byte_identical_to_no_flag(tmp_path, loaders):
    plain = run(tmp_path, loaders)
    zero = run(tmp_path, loaders, "--ema-decay", "0")  # same out_dir: args (out_dir included) must match
    assert json.dumps(without_timing(plain)) == json.dumps(without_timing(zero))
    assert not any("ema" in key for key in plain["history"][0])


def test_ema_is_evaluation_only(tmp_path, loaders):
    """With EMA on, the raw-weights run is unchanged (same losses and accuracies); EMA numbers are added."""
    plain = run(tmp_path / "a", loaders)
    with_ema = run(tmp_path / "b", loaders, "--ema-decay", "0.999")
    for before, after in zip(plain["history"], with_ema["history"]):
        for key in ("train_loss", "test_loss", "train_acc", "test_acc"):
            assert before[key] == after[key], key
        assert {"ema_test_acc", "ema_test_loss"} <= set(after)
    assert with_ema["final_ema_test_acc"] == with_ema["history"][-1]["ema_test_acc"]


def shared_toy() -> nn.Module:
    """One Linear used in 3 slots (like a looped block) plus a distinct one."""
    torch.manual_seed(0)
    shared = nn.Linear(4, 4)
    return nn.Sequential(nn.Linear(4, 4), shared, shared, shared)


def sgd_steps(model: nn.Module, ema: SharedSafeEma, steps: int, check=None) -> None:
    """`steps` SGD steps on random data, updating the EMA after each one; `check(model, ema)` after every step."""
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(steps):
        loss = model(torch.randn(8, 4)).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        ema.update(model)
        if check is not None:
            check(model, ema)


def test_ema_differs_after_100_steps():
    model = shared_toy()
    ema = SharedSafeEma(model, decay=0.999)
    sgd_steps(model, ema, 100)
    assert not torch.equal(ema.module[1].weight, model[1].weight)


def test_decay_zero_tracks_raw_weights_every_step():
    def same(model, ema):
        for raw, avg in zip(model.parameters(), ema.module.parameters()):
            assert torch.equal(raw, avg)

    model = shared_toy()
    sgd_steps(model, SharedSafeEma(model, decay=0.0), 5, check=same)


def test_shared_weight_is_averaged_once_per_step():
    """ema = 0.999 * ema + 0.001 * w exactly, even though the weight sits in 3 slots (plain ModelEmaV3: 3 times)."""
    model = shared_toy()
    ema = SharedSafeEma(model, decay=0.999)
    before = ema.module[1].weight.detach().clone()
    with torch.no_grad():
        model[1].weight.add_(1.0)
    ema.update(model)
    expected = torch.lerp(before, model[1].weight.detach(), 0.001)
    assert torch.allclose(ema.module[1].weight, expected, atol=1e-7)
    assert ema.module[1] is ema.module[2]  # the copy keeps the sharing


def test_make_ema_off_and_bad_values():
    model = shared_toy()
    assert make_ema(model, 0.0) is None
    assert isinstance(make_ema(model, 0.999), SharedSafeEma)
    with pytest.raises(ValueError):
        make_ema(model, 1.0)
