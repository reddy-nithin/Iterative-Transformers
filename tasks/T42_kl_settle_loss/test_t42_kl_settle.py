"""T42 checks for --kl-settle-weight (src.kl_settle): weight 0 = T11-d, no gradient into the later loop's logits,
zero for identical loops, and a hand-computed value on a 2-image, 3-class toy."""
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from src.kl_settle import forward_kl_settle, kl_settle_term
from src.models import build_unrolled
from src.train import check_options, forward_and_loss, parse_args

torch.manual_seed(0)
IMAGES = torch.randn(2, 3, 224, 224)
LABELS = torch.tensor([3, 7])


@pytest.fixture(scope="module")
def model() -> nn.Module:
    torch.manual_seed(1)
    return build_unrolled(3, pretrained=False).eval()


def test_weight_zero_reproduces_t11d(model):
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    with torch.no_grad():
        logits, loss, _ = forward_and_loss(model, IMAGES, LABELS, criterion, "none")
        kl_logits, kl_loss, ce_final, extra = forward_kl_settle(model, IMAGES, LABELS, criterion, 0.0)
    assert torch.equal(logits, kl_logits)
    assert torch.equal(loss, kl_loss) and torch.equal(loss, ce_final)
    assert extra["train_kl_settle"] >= 0


def test_weight_zero_keeps_the_old_code_path():
    """run_training only calls forward_kl_settle when the weight is > 0; at 0 the Namespace equals the no-flag one."""
    base = ["--model", "unroll", "--unique-blocks", "3"]
    assert vars(parse_args(base)) == vars(parse_args(base + ["--kl-settle-weight", "0"]))


def test_no_gradient_into_the_last_loop():
    logits = [torch.randn(4, 5, requires_grad=True) for _ in range(10)]
    kl_settle_term(logits).backward()
    assert logits[-1].grad is None
    assert all(t.grad is not None and t.grad.abs().sum() > 0 for t in logits[:-1])


def test_identical_loops_give_zero():
    same = torch.randn(4, 5)
    assert kl_settle_term([same.clone() for _ in range(10)]).item() == pytest.approx(0.0, abs=1e-7)


def test_hand_computed_toy():
    """2 images, 3 classes, 2 loops: KL(p_2 || p_1) by hand, batch mean."""
    loop1 = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    loop2 = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    p1 = [[1 / 3] * 3, [math.e / (math.e + 2), 1 / (math.e + 2), 1 / (math.e + 2)]]
    p2 = [[math.e / (math.e + 2), 1 / (math.e + 2), 1 / (math.e + 2)]] * 2
    by_hand = sum(sum(q * math.log(q / p) for q, p in zip(p2[i], p1[i])) for i in range(2)) / 2
    assert kl_settle_term([loop1, loop2]).item() == pytest.approx(by_hand, rel=1e-6)
    assert by_hand > 0
    expected = F.kl_div(F.log_softmax(loop1, -1), F.softmax(loop2, -1), reduction="batchmean").item()
    assert by_hand == pytest.approx(expected, rel=1e-6)


def test_option_checks():
    base = ["--model", "unroll", "--unique-blocks", "3", "--kl-settle-weight", "0.1"]
    check_options(parse_args(base))
    for extra in (["--readout-loss", "every_loop"], ["--random-loops"], ["--kl-settle-weight", "-1"]):
        with pytest.raises(ValueError):
            check_options(parse_args(base + extra))
    with pytest.raises(ValueError):
        check_options(parse_args(["--model", "baseline", "--kl-settle-weight", "0.1"]))
