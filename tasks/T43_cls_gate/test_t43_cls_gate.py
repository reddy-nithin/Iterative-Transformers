"""T43 checks for --cls-gate (src.cls_gate): off = T11-d bit for bit, the three formulas at alpha = 1 and alpha = 0,
patch tokens untouched by the gate, the gate's 193 parameters train, and the per-loop alpha bookkeeping."""
import pytest
import torch
from torch import nn

from src.cls_gate import GatedCLSBlock, block_changes, find_gate
from src.models import build_baseline, build_unrolled
from src.train import model_kwargs, parse_args

torch.manual_seed(0)
IMAGES = torch.randn(2, 3, 224, 224)
LABELS = torch.tensor([3, 7])
MODES = ("literal", "whole", "mlp_only")


@pytest.fixture(scope="module")
def source() -> nn.Module:
    """Random-weight ViT-Tiny (seeded), shared by every layout below."""
    torch.manual_seed(1)
    return build_baseline(pretrained=False).eval()


def layout(source: nn.Module, **kwargs) -> nn.Module:
    """2+10 (T11-d layout) built from a fresh copy of `source`, with the given build_unrolled options."""
    clone = build_baseline(pretrained=False)
    clone.load_state_dict(source.state_dict())
    return build_unrolled(3, source=clone, **kwargs).eval()


def test_gate_none_is_t11d_bit_for_bit(source):
    plain, gated_off = layout(source), layout(source, cls_gate="none")
    assert torch.equal(plain(IMAGES), gated_off(IMAGES))
    assert sum(p.numel() for p in plain.parameters()) == sum(p.numel() for p in gated_off.parameters())


@pytest.mark.parametrize("mode", MODES)
def test_gate_adds_193_parameters_and_starts_near_095(source, mode):
    model = layout(source, cls_gate=mode)
    extra = sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in layout(source).parameters())
    assert extra == 193
    gate = find_gate(model)
    assert torch.sigmoid(gate.gate_b).item() == pytest.approx(0.9526, abs=1e-4)


def block_input(source: nn.Module) -> tuple[nn.Module, torch.Tensor]:
    """(repeated block B2, a realistic input to it: tokens after B0 and B1)."""
    model = layout(source)
    x = model.patch_embed(IMAGES)
    x = model._pos_embed(x)
    x = model.blocks[1](model.blocks[0](x))
    return model.blocks[2], x


@pytest.mark.parametrize("mode", ("whole", "mlp_only"))
def test_alpha_one_equals_normal_block(source, mode):
    block, x = block_input(source)
    gated = GatedCLSBlock(block, mode, n_loops=10, dim=192, bias=3.0).eval()
    gated.forced_alpha = 1.0
    with torch.no_grad():
        assert torch.allclose(gated(x), block(x), atol=1e-5)


def test_alpha_zero_whole_freezes_cls_literal_gives_h(source):
    block, x = block_input(source)
    with torch.no_grad():
        a, _ = block_changes(block, x)
        whole = GatedCLSBlock(block, "whole", 10, 192, 3.0).eval()
        literal = GatedCLSBlock(block, "literal", 10, 192, 3.0).eval()
        whole.forced_alpha = literal.forced_alpha = 0.0
        assert torch.equal(whole(x)[:, 0], x[:, 0])
        assert torch.allclose(literal(x)[:, 0], (x + a)[:, 0], atol=1e-6)


def test_block_changes_rebuild_the_block(source):
    block, x = block_input(source)
    with torch.no_grad():
        a, m = block_changes(block, x)
        assert torch.allclose(x + a + m, block(x), atol=1e-6)


def test_patch_tokens_identical_across_variants(source):
    block, x = block_input(source)
    with torch.no_grad():
        normal = block(x)
        for mode in MODES:
            gated = GatedCLSBlock(block, mode, 10, 192, 3.0).eval()
            assert torch.allclose(gated(x)[:, 1:], normal[:, 1:], atol=1e-6), mode


@pytest.mark.parametrize("mode", MODES)
def test_gate_parameters_get_gradient(source, mode):
    model = layout(source, cls_gate=mode).train()
    gate = find_gate(model)
    with torch.no_grad():
        gate.gate_w.normal_(0, 0.1)  # at w = 0 the w gradient still flows; nonzero w also checks the layernorm path
    nn.functional.cross_entropy(model(IMAGES), LABELS).backward()
    assert gate.gate_w.grad is not None and gate.gate_w.grad.abs().sum() > 0
    assert gate.gate_b.grad is not None and gate.gate_b.grad.abs() > 0


def test_alpha_stats_per_loop_and_trace(source):
    model = layout(source, cls_gate="whole").train()
    gate = find_gate(model)
    gate.trace = []
    with torch.no_grad():
        model(IMAGES)
        model(IMAGES)
    assert len(gate.trace) == 20 and gate.trace[0].shape == (2,)
    stats = gate.alpha_stats()
    assert list(stats) == [f"alpha_mean_l{t:02d}" for t in range(1, 11)]
    assert all(0 < v < 1 for v in stats.values())
    assert gate.alpha_count.sum() == 0  # reset after reading


def test_flags_reach_model_kwargs():
    args = parse_args(["--model", "unroll", "--unique-blocks", "3", "--cls-gate", "literal"])
    assert model_kwargs(args) == {"unique_blocks": 3, "cls_gate": "literal", "cls_gate_bias": 3.0}
    assert model_kwargs(parse_args(["--model", "unroll", "--unique-blocks", "3"])) == {"unique_blocks": 3}


def test_gate_with_other_extras_is_refused(source):
    with pytest.raises(ValueError):
        layout(source, cls_gate="whole", loop_scales=True)
    with pytest.raises(ValueError):
        layout(source, cls_gate="whole", cls_only_loop=True)


def test_fixed_depth_reference_is_best_mix_not_neighbour_line():
    """Non-monotone per-loop top-1 (final-only training) must not hand an exit rule a fake win."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import exit_rule as er
    curve = [0.89, 0.82, 1.67, 1.62, 0.33, 9.83, 0.03, 49.17, 0.0, 70.5]
    assert er.best_mix_envelope(curve) == ([1.0, 10.0], [0.89, 70.5])
    assert abs(er.fixed_at(curve, 8.91) - 62.07) < 0.01  # neighbour line would give ~4.6
    concave = [10.0, 50.0, 60.0, 62.0]
    assert er.best_mix_envelope(concave) == ([1.0, 2.0, 3.0, 4.0], concave)
    assert er.fixed_at(concave, 4.0) == 62.0
