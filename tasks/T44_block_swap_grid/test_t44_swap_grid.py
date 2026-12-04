"""T44 checks for swap_grid.py: swapping block i into slot i returns the unswapped logits exactly, the original model is
unchanged by a swap, the 12blk card matches a baseline checkpoint, and the ranking reads slots 3..12."""
import importlib.util
from pathlib import Path

import pytest
import torch

from src.models import build_baseline
from src.train import save_checkpoint

SPEC = importlib.util.spec_from_file_location("swap_grid", Path(__file__).with_name("swap_grid.py"))
swap_grid = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(swap_grid)

torch.manual_seed(0)
IMAGES = torch.randn(2, 3, 224, 224)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(1)
    return build_baseline(pretrained=False).eval()


def test_swap_into_own_slot_is_exact(model):
    with torch.no_grad():
        assert torch.equal(swap_grid.swapped(model, 5, 5)(IMAGES), model(IMAGES))


def test_original_unchanged_after_swap(model):
    before = {k: v.clone() for k, v in model.state_dict().items()}
    clone = swap_grid.swapped(model, 3, 9)
    assert torch.equal(clone.blocks[8].attn.qkv.weight, model.blocks[2].attn.qkv.weight)
    assert clone.blocks[8] is not model.blocks[2]
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    with torch.no_grad():
        assert not torch.equal(clone(IMAGES), model(IMAGES))


def test_load_and_card_cross_check(model, tmp_path):
    path = tmp_path / "t37.pt"
    save_checkpoint(str(path), model, "baseline", {}, 30, 85.08)
    loaded, checkpoint = swap_grid.load_model(str(path))
    with torch.no_grad():
        assert torch.equal(loaded(IMAGES), model(IMAGES))
    assert swap_grid.card_kwargs_match(checkpoint)


def test_ranking_uses_slots_3_to_12():
    grid = [[float(block * 100 + slot) for slot in range(1, 13)] for block in range(1, 13)]
    ranking = swap_grid.slot_ranking(grid)
    assert ranking[0][0] == 12
    assert ranking[0][1] == pytest.approx(1200 + sum(range(3, 13)) / 10)
