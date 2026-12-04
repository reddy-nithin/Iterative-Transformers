"""T45 checks for --loop-scales and --registers (src.loop_extras): at the start (scales = 1) and with 0 registers the
output equals T11-d's; parameter counts; registers ride along and are dropped by the head; per-loop scales reset."""
import pytest
import torch
from torch import nn

from src.loop_extras import LoopScaledBlock, RegisterAppend
from src.models import build_baseline, build_unrolled
from src.per_loop_readout import per_loop_logits
from src.train import model_kwargs, parse_args

torch.manual_seed(0)
IMAGES = torch.randn(2, 3, 224, 224)
LABELS = torch.tensor([3, 7])


@pytest.fixture(scope="module")
def source() -> nn.Module:
    torch.manual_seed(1)
    return build_baseline(pretrained=False).eval()


def layout(source: nn.Module, **kwargs) -> nn.Module:
    clone = build_baseline(pretrained=False)
    clone.load_state_dict(source.state_dict())
    return build_unrolled(3, source=clone, **kwargs).eval()


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def test_scales_at_one_equal_t11d(source):
    plain, scaled = layout(source), layout(source, loop_scales=True)
    with torch.no_grad():
        assert torch.equal(plain(IMAGES), scaled(IMAGES))
        for t in range(1, 11):
            assert all(torch.equal(s, torch.ones(192)) for s in scaled.blocks[2].scales(t))


def test_zero_registers_equal_t11d(source):
    with torch.no_grad():
        assert torch.equal(layout(source)(IMAGES), layout(source, registers=0)(IMAGES))


def test_parameter_counts(source):
    base = n_params(layout(source))
    assert n_params(layout(source, loop_scales=True)) - base == 9_824
    assert n_params(layout(source, registers=4)) - base == 4 * 192


def test_registers_ride_along_and_are_dropped(source):
    model = layout(source, registers=4)
    assert isinstance(model.patch_drop, RegisterAppend)
    sizes = []
    handle = model.blocks[2].register_forward_hook(lambda m, a, out: sizes.append(out.shape[1]))
    with torch.no_grad():
        logits = model(IMAGES)
    handle.remove()
    assert sizes == [201] * 10  # 1 CLS + 196 patches + 4 registers in every loop
    assert logits.shape == (2, 100)
    with torch.no_grad():
        assert torch.allclose(per_loop_logits(model, IMAGES)[-1], logits)


def test_registers_get_gradient(source):
    model = layout(source, registers=4).train()
    nn.functional.cross_entropy(model(IMAGES), LABELS).backward()
    assert model.patch_drop.registers.grad.abs().sum() > 0


def test_scales_train_and_reset_every_pass(source):
    model = layout(source, loop_scales=True).train()
    nn.functional.cross_entropy(model(IMAGES), LABELS).backward()
    body = model.blocks[2]
    assert isinstance(body, LoopScaledBlock)
    assert body.calls == 0  # reset after the 10th loop
    assert body.scale_mlp[2].weight.grad.abs().sum() > 0
    with torch.no_grad():
        body.scale_mlp[2].bias.normal_(0, 0.1)
        model.eval()
        first, second = model(IMAGES), model(IMAGES)
        assert torch.equal(first, second)
        assert torch.allclose(per_loop_logits(model, IMAGES)[-1], first)


def test_scales_differ_by_loop_once_trained(source):
    body = layout(source, loop_scales=True).blocks[2]
    with torch.no_grad():
        body.scale_mlp[2].weight.normal_(0, 0.1)
        assert not torch.equal(body.scales(1)[0], body.scales(10)[0])


def test_flags_reach_model_kwargs():
    base = ["--model", "unroll", "--unique-blocks", "3"]
    assert model_kwargs(parse_args(base + ["--loop-scales"])) == {"unique_blocks": 3, "loop_scales": True}
    assert model_kwargs(parse_args(base + ["--registers", "4"])) == {"unique_blocks": 3, "registers": 4}


def test_scales_and_registers_together_refused(source):
    with pytest.raises(ValueError):
        layout(source, loop_scales=True, registers=4)
