"""T33 checks for --distill (src.distill): off = T11-d, the teacher stays frozen, the path ladder pairs loop k with
teacher block k + 1 (0-based), the fades, no teacher keys in the checkpoint, and a 1-epoch run of every arm.
(EMA checks are shared with tests/test_ema.py.)"""
import json

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import src.distill as distill
from src.distill import (DISTILL_MODES, Distiller, path_weight, student_loop_states, teacher_layer_states,
                         tf_lambda)
from src.models import build_baseline, build_unrolled
from src.per_loop_readout import readout
from src.train import check_options, parse_args, save_checkpoint
from src.train_core import run_training

torch.manual_seed(0)
IMAGES = torch.randn(2, 3, 224, 224)
LABELS = torch.tensor([3, 7])
ARMS = DISTILL_MODES[1:]


@pytest.fixture(scope="module")
def teacher() -> nn.Module:
    torch.manual_seed(2)
    return build_baseline(pretrained=False).eval().requires_grad_(False)


@pytest.fixture
def student() -> nn.Module:
    torch.manual_seed(1)
    return build_unrolled(3, pretrained=False).train()


def test_student_states_readout_is_the_normal_output(student):
    student.eval()
    with torch.no_grad():
        states, head = student_loop_states(student, IMAGES)
        assert head == 2 and len(states) == 10
        assert torch.equal(readout(student, states[-1], []), student(IMAGES))


@pytest.mark.parametrize("mode", ARMS)
def test_teacher_gets_no_gradient_and_stays_unchanged(student, teacher, mode):
    before = {k: v.clone() for k, v in teacher.state_dict().items()}
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3)
    _, loss, _, stats = Distiller(mode, teacher).step(student, IMAGES, LABELS, nn.CrossEntropyLoss(), 0, 100)
    loss.backward()
    opt.step()
    assert all(p.grad is None for p in teacher.parameters())
    assert all(torch.equal(before[k], v) for k, v in teacher.state_dict().items())
    assert stats["train_distill_loss"] > 0


def test_path_ladder_indices(student, teacher, monkeypatch):
    """Loop k (1..10) is compared with 0-based teacher block k + 1 (1-based layer k + 2); its TF input is block k."""
    pairs = []
    monkeypatch.setattr(distill, "path_term", lambda s, t, w: pairs.append((s, t)) or torch.zeros(()))
    states = [torch.full((1, 197, 192), float(k)) for k in range(1, 11)]
    teacher_states = [torch.full((1, 197, 192), 100.0 + i) for i in range(12)]
    Distiller("path_tf_quarter", teacher).path_copy(student, states, 2, teacher_states, lam=0.0)
    assert [(s[0, 0, 0].item(), t[0, 0, 0].item()) for s, t in pairs] == [(k, 100 + k + 1) for k in range(1, 11)]
    assert [t.shape for t in teacher_layer_states(teacher, IMAGES)] == [torch.Size([2, 197, 192])] * 12

    pairs.clear()
    body = student.blocks[2]
    fed = []
    handle = body.register_forward_hook(lambda m, a, out: fed.append(a[0][0, 0, 0].item()))
    with torch.no_grad():
        Distiller("path_tf_quarter", teacher).path_copy(student, states, 2, teacher_states, lam=0.5)
    handle.remove()
    assert fed == [100.0 + k for k in range(1, 11)]  # TF input for loop k = 0-based teacher block k
    assert [t[0, 0, 0].item() for _, t in pairs[10:]] == [100 + k + 1 for k in range(1, 11)]


def test_fade_schedules():
    total = 1000
    assert tf_lambda("path_tf_quarter", 0, total) == 0.5
    assert tf_lambda("path_tf_quarter", 125, total) == pytest.approx(0.25)
    assert tf_lambda("path_tf_quarter", 250, total) == 0.0
    assert tf_lambda("path_tf_half", 250, total) == pytest.approx(0.25)
    assert tf_lambda("path_tf_half", 500, total) == 0.0
    assert tf_lambda("path_full_readout", 125, total) == pytest.approx(0.25)
    assert tf_lambda("path_off_quarter", 0, total) == 0.0 and tf_lambda("final_logits", 0, total) == 0.0
    assert path_weight("path_off_quarter", 0, total) == 1.0
    assert path_weight("path_off_quarter", 125, total) == pytest.approx(0.5)
    assert path_weight("path_off_quarter", 250, total) == 0.0
    assert path_weight("path_off_half", 250, total) == pytest.approx(0.5)
    assert path_weight("path_off_half", 999, total) == 0.0
    assert path_weight("path_tf_quarter", 999, total) == 1.0
    assert path_weight("final_cls", 0, total) == 0.0


def test_full_readout_uses_equal_weights(student, teacher):
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    with torch.no_grad():
        _, _, ce, _ = Distiller("path_full_readout", teacher).step(student, IMAGES, LABELS, criterion, 0, 100)
        states, _ = student_loop_states(student, IMAGES)
        expected = torch.stack([criterion(readout(student, s, []), LABELS) for s in states]).mean()
    assert torch.allclose(ce, expected)


def test_option_checks():
    base = ["--model", "unroll", "--unique-blocks", "3", "--distill", "final_logits"]
    with pytest.raises(ValueError, match="teacher-checkpoint"):
        check_options(parse_args(base))
    check_options(parse_args(base + ["--teacher-checkpoint", "x.pt"]))
    for extra in (["--readout-loss", "every_loop"], ["--kl-settle-weight", "0.1"], ["--registers", "4"]):
        with pytest.raises(ValueError):
            check_options(parse_args(base + ["--teacher-checkpoint", "x.pt"] + extra))


@pytest.fixture
def loaders():
    generator = torch.Generator().manual_seed(0)
    data = TensorDataset(torch.randn(8, 3, 224, 224, generator=generator), torch.randint(0, 100, (8,), generator=generator))
    return DataLoader(data, batch_size=4, shuffle=True), DataLoader(data, batch_size=4)


@pytest.mark.parametrize("mode", ARMS)
def test_one_epoch_per_arm(tmp_path, loaders, teacher, monkeypatch, mode):
    """Every arm trains 2 epochs on 8 images; rec keys present; the checkpoint holds the student only."""
    monkeypatch.setattr("src.train_core.measure_throughput", lambda model, device: 0.0)
    teacher_path = tmp_path / "teacher.pt"
    save_checkpoint(str(teacher_path), teacher, "baseline", {}, 1, 0.0)
    args = parse_args(["--model", "unroll", "--unique-blocks", "3", "--epochs", "2", "--subset", "8",
                       "--out-dir", str(tmp_path), "--num-workers", "0", "--ema-decay", "0.999",
                       "--save-checkpoint", str(tmp_path / "student.pt"), "--distill", mode,
                       "--teacher-checkpoint", str(teacher_path)])
    check_options(args)
    info = run_training(args, loaders=loaders)
    rec = info["history"][-1]
    assert {"train_ce", "teacher_test_acc", "ema_test_acc"} <= set(rec)
    assert "teacher_test_acc" in info and "final_ema_test_acc" in info
    if mode.startswith("path_tf") or mode == "path_full_readout":
        assert "tf_lambda" in rec
    if mode.startswith("path_off"):
        assert rec["path_weight"] == 0.0  # 2 epochs: the fade is over by the end
    else:
        assert "train_distill_loss" in rec
    checkpoint = torch.load(tmp_path / "student.pt", map_location="cpu", weights_only=False)
    assert not any("teacher" in key for key in checkpoint["state_dict"])
    assert checkpoint["model_kwargs"] == {"unique_blocks": 3}
    assert json.loads((tmp_path / "unroll.json").read_text())["history"][-1]["epoch"] == 2
