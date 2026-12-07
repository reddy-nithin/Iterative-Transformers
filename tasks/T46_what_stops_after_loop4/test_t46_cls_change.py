"""T46 checks: the collector on a random-weight 2+10 ViT-Tiny (split = real update, last loop = model output, zero
update when the block adds nothing), and the pure analysis functions on hand-made matrices.

Run from the repo root:  (PYTHONPATH=. .venv/bin/python -m pytest tasks/T46_what_stops_after_loop4 -q)
"""
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cls_change import (  # noqa: E402
    collect,
    difficulty_groups,
    ema,
    flip_share,
    group_label,
    q1_stopped,
    q2_hard_images,
    transitions,
)
from exit_rule import exit_point, fixed_depth  # noqa: E402  (T43, on the path via cls_change)

from src.models import build_baseline, build_unrolled  # noqa: E402

torch.manual_seed(0)
IMAGES = torch.randn(2, 3, 224, 224)
LABELS = torch.tensor([3, 7])


@pytest.fixture(scope="module")
def model() -> nn.Module:
    """Random-weight 2+10 (T11-d layout)."""
    torch.manual_seed(1)
    source = build_baseline(pretrained=False)
    return build_unrolled(3, source=source, pretrained=False).eval()


def test_collect_split_and_last_loop(model):
    out = collect(model, [(IMAGES, LABELS)], torch.device("cpu"), n_loops=10)
    assert out["rel_cls"].shape == (10, 2)
    assert out["logits"].shape == (10, 2, 100)
    assert out["split_err_max"] < 1e-4
    with torch.no_grad():
        assert torch.equal(out["preds"][-1], model(IMAGES).argmax(dim=-1))
    assert torch.isnan(out["cos_d"][0]).all() and torch.isnan(out["kl"][0]).all()
    assert not torch.isnan(out["cos_d"][1:]).any()


def test_zero_update_gives_zero_change():
    torch.manual_seed(2)
    model = build_unrolled(3, source=build_baseline(pretrained=False), pretrained=False).eval()
    body = model.blocks[2]
    for layer in (body.attn.proj, body.mlp.fc2):
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
    out = collect(model, [(IMAGES, LABELS)], torch.device("cpu"), n_loops=4)
    assert float(out["rel_cls"].abs().max()) == 0.0
    assert float(out["patch_rel"].abs().max()) == 0.0
    assert float(out["z_step"].abs().max()) < 1e-6


# 4 loops x 4 images. Image 0 right from loop 1; image 1 right from loop 3; image 2 never; image 3 right at loop 2
# then wrong at loop 4.
CORRECT = torch.tensor([[1, 0, 0, 0], [1, 0, 0, 1], [1, 1, 0, 1], [1, 1, 0, 0]], dtype=torch.bool)


def test_transitions():
    w2r, r2w = transitions(CORRECT)
    assert w2r == [0, 1, 1, 0]
    assert r2w == [0, 0, 0, 1]


def test_flip_share():
    preds = torch.tensor([[1, 2], [1, 3], [1, 3]])
    assert flip_share(preds) == [None, 50.0, 0.0]


def test_group_label():
    assert [group_label(e) for e in (1, 2, 4, 5, 17, 0)] == ["1", "2", "4", "5+", "5+", "never"]


def fake_out(correct: torch.Tensor, rel: torch.Tensor) -> dict:
    """preds = label where right, label + 1 where wrong."""
    labels = torch.arange(correct.shape[1])
    preds = torch.where(correct, labels.unsqueeze(0), labels.unsqueeze(0) + 1)
    return {"preds": preds, "labels": labels, "rel_cls": rel}


def test_difficulty_groups_counts():
    out = fake_out(CORRECT, torch.ones(4, 4))
    groups = difficulty_groups(out)
    assert groups["1"]["n"] == 1 and groups["2"]["n"] == 1 and groups["3"]["n"] == 1 and groups["never"]["n"] == 1
    assert groups["2"]["right_to_wrong_after_4"] == 0  # image 3 breaks AT loop 4; "after 4" counts loops 5+
    assert groups["2"]["rel_cls_per_loop"] == [1.0, 1.0, 1.0, 1.0]
    assert groups["5+"] == {"n": 0}


def test_q1_stopped_rule():
    table = [{"loop": t, "x": v} for t, v in ((1, None), (2, 1.0), (3, 0.5), (4, 0.2), (5, 0.05))]
    table_b = [{"loop": t, "x": v} for t, v in ((1, None), (2, 1.0), (3, 0.8), (4, 0.6), (5, 0.5))]
    assert q1_stopped(table, keys=("x",))["quantities"]["x"]["stopped"] is True
    assert q1_stopped(table_b, keys=("x",))["quantities"]["x"]["stopped"] is False


def test_q2_verdicts():
    # 12 loops, 2 images: image 0 right from loop 1 (easy), image 1 wrong until loop 10 (hard, fixed late).
    correct = torch.zeros(12, 2, dtype=torch.bool)
    correct[:, 0] = True
    correct[9:, 1] = True
    rel = torch.full((12, 2), 0.01)
    rel[:, 1] = 0.05  # the hard image keeps moving 5x more
    q2 = q2_hard_images(fake_out(correct, rel))
    assert q2["ratio_hard_over_easy"] == pytest.approx(5.0)
    assert q2["verdict"] == "yes"
    rel[:, 1] = 0.01
    assert q2_hard_images(fake_out(correct, rel))["verdict"] == "mixed"
    correct[9:, 1] = False
    assert q2_hard_images(fake_out(correct, rel))["verdict"] == "no"


def test_ema():
    signal = torch.tensor([[4.0], [0.0], [2.0]])
    assert ema(signal, beta=0.5).squeeze(1).tolist() == [4.0, 2.0, 2.0]


def test_epsilon_extremes_match_fixed_depth():
    signal = torch.rand(4, 4)
    never = exit_point(signal, CORRECT, float("-inf"), first_loop=2)
    always = exit_point(signal, CORRECT, float("inf"), first_loop=2)
    fixed = fixed_depth(CORRECT)
    assert never == (4.0, pytest.approx(fixed[3]))
    assert always == (2.0, pytest.approx(fixed[1]))
