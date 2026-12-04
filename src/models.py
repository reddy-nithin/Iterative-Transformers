"""Model builders: ViT-Tiny baselines, the iterative (shared-block) variant, shared block + per-loop LoRA, and
head + repeated body + tail."""
import copy

import timm
import torch
from torch import nn

from src.cls_gate import GatedCLSBlock
from src.cls_only_loop import CLSOnlyBlock
from src.concat_inject import ConcatInjectBody
from src.coverage_mask import CoverageMaskLoop
from src.head_body_tail import InjectedLoop
from src.loop_extras import LoopScaledBlock, add_registers
from src.lora_loop import LoRALoopBlocks
from src.zero_mean_value import ZeroMeanValueBlock

MODEL_NAME = "vit_tiny_patch16_224"
NUM_CLASSES = 100
INITS = ("block", "avg")


def build_baseline(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """Normal ViT-Tiny: 12 different blocks. Head is re-initialised for `num_classes`."""
    return timm.create_model(MODEL_NAME, pretrained=pretrained, num_classes=num_classes)


def build_scratch(num_classes: int = NUM_CLASSES) -> nn.Module:
    """Same architecture as the baseline with random weights (the 'zeroed weights' control)."""
    return build_baseline(num_classes, pretrained=False)


def _average_block(blocks: nn.ModuleList) -> nn.Module:
    """A fresh copy of blocks[0] whose every parameter is the mean over all blocks."""
    avg = copy.deepcopy(blocks[0])
    with torch.no_grad():
        for name, p in avg.named_parameters():
            p.copy_(torch.stack([dict(b.named_parameters())[name] for b in blocks]).mean(0))
    return avg


def _mean_of_block_range(blocks: list[nn.Module], block_range: tuple[int, int], plain_layout: bool) -> nn.Module:
    """T38: a new block whose every parameter is the element-wise mean over blocks[start..end] (inclusive)."""
    start, end = block_range
    if not 0 <= start <= end < len(blocks):
        raise ValueError(f"body_init_range needs 0 <= start <= end <= {len(blocks) - 1}, got ({start}, {end})")
    if not plain_layout:
        raise ValueError("body_init_range (T38) works with the plain unrolled layout only")
    return _average_block(nn.ModuleList(blocks[start:end + 1]))


def _shared_block(source: nn.Module, init: str, block_idx: int) -> nn.Module:
    if init not in INITS:
        raise ValueError(f"unknown init {init!r}; choose from {list(INITS)}")
    return source.blocks[block_idx] if init == "block" else _average_block(source.blocks)


def build_iterative(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    block_idx: int = 0,
    init: str = "block",
    source: nn.Module | None = None,
) -> nn.Module:
    """ViT-Tiny whose 12 blocks are ONE block applied 12 times.

    `init="block"` reuses pretrained block `block_idx`; `init="avg"` uses the mean of all 12.
    `[block] * depth` puts the *same object* in the Sequential 12 times, so there is one
    set of weights and `.parameters()` counts them once. `source` lets tests pass in the
    model whose blocks to use.
    """
    model = source if source is not None else build_baseline(num_classes, pretrained)
    shared = _shared_block(model, init, block_idx)
    model.blocks = nn.Sequential(*[shared] * len(model.blocks))
    return model


def build_unrolled(
    unique_blocks: int,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    source: nn.Module | None = None,
    coverage_mask: bool = False,
    coverage_mask_v2_eta: float | None = None,
    zero_mean_value: bool = False,
    cls_only_loop: bool = False,
    concat_inject: bool = False,
    body_loops: int | None = None,
    body_init_range: tuple[int, int] | None = None,
    cls_gate: str = "none",
    cls_gate_bias: float = 3.0,
    loop_scales: bool = False,
    registers: int = 0,
) -> nn.Module:
    """Progressive unrolling: the first `unique_blocks - 1` pretrained blocks keep their own weights, and
    pretrained block `unique_blocks - 1` fills every remaining slot (one shared object).

    unique_blocks=1 is block 0 x12 (same as `build_iterative`); unique_blocks=12 is the normal ViT-Tiny.
    `coverage_mask=True` (T14) puts a coverage mask on the repeated block's CLS attention
    (`src.coverage_mask.CoverageMaskLoop`, +1 parameter); off, the blocks are a plain `nn.Sequential` as before.
    `coverage_mask_v2_eta=<eta>` (T16) puts the v2 mask there instead: fixed eta, no new parameters.
    `zero_mean_value=True` (T20): the repeated block's CLS row reads zero-mean patch values
    (`src.zero_mean_value.ZeroMeanValueBlock`, no new parameters).
    `cls_only_loop=True` (T28): the repeated block updates only the CLS row; patches stay the head output
    (`src.cls_only_loop.CLSOnlyBlock`, no new parameters).
    `concat_inject=True` (T29): concat + linear adapter injection of the head output before every loop
    (`src.concat_inject.ConcatInjectBody`, +2C*C+C parameters).
    `body_loops=N` (T36): apply the repeated block N times instead of filling the remaining slots (default None =
    `depth - unique_blocks + 1`, as before). Plain layout only; the parameter count does not change.
    `body_init_range=(start, end)` (T38): the repeated block starts as the element-wise mean of pretrained blocks
    start..end (inclusive, 0-based) instead of block `unique_blocks - 1` (default None, as before). Plain layout only;
    the parameter count does not change.
    `cls_gate` in {literal, whole, mlp_only} (T43): learned gate alpha on the repeated block's CLS update
    (`src.cls_gate.GatedCLSBlock`, +dim+1 parameters, b starts at `cls_gate_bias`); "none" = as before.
    `loop_scales=True` (T45-a): per-loop scales from the loop number (`src.loop_extras.LoopScaledBlock`, +9,824).
    `registers=N` (T45-b): N learned register tokens after the patches (`src.loop_extras.add_registers`, +N*dim).
    These three are plain-layout only, at most one of them per model (one change per run).
    """
    model = source if source is not None else build_baseline(num_classes, pretrained)
    blocks = list(model.blocks)
    depth = len(blocks)
    if not 1 <= unique_blocks <= depth:
        raise ValueError(f"unique_blocks must be in 1..{depth}, got {unique_blocks}")
    distinct, repeated = blocks[: unique_blocks - 1], blocks[unique_blocks - 1]
    n_loops = depth - unique_blocks + 1
    if body_loops is not None:
        if body_loops < 1:
            raise ValueError(f"body_loops must be >= 1, got {body_loops}")
        if coverage_mask or coverage_mask_v2_eta is not None or zero_mean_value or cls_only_loop or concat_inject:
            raise ValueError("body_loops (T36) works with the plain unrolled layout only")
        n_loops = body_loops
    if body_init_range is not None:
        repeated = _mean_of_block_range(blocks, body_init_range,
                                        plain_layout=not (coverage_mask or coverage_mask_v2_eta is not None
                                                          or zero_mean_value or cls_only_loop or concat_inject))
    if sum([coverage_mask, coverage_mask_v2_eta is not None, zero_mean_value, cls_only_loop, concat_inject]) > 1:
        raise ValueError("pick at most one of coverage_mask (T14), coverage_mask_v2_eta (T16), zero_mean_value (T20), "
                         "cls_only_loop (T28), concat_inject (T29)")
    extras = {"cls_gate": cls_gate != "none", "loop_scales": loop_scales, "registers": registers != 0}
    if any(extras.values()):
        if sum(extras.values()) > 1:
            raise ValueError("pick at most one of cls_gate (T43), loop_scales (T45-a), registers (T45-b)")
        if coverage_mask or coverage_mask_v2_eta is not None or zero_mean_value or cls_only_loop or concat_inject:
            raise ValueError("cls_gate / loop_scales / registers work with the plain unrolled layout only")
    if registers < 0:
        raise ValueError(f"registers must be >= 0, got {registers}")
    if cls_gate != "none":
        looped = GatedCLSBlock(repeated, cls_gate, n_loops, model.embed_dim, cls_gate_bias)
        model.blocks = nn.Sequential(*distinct, *[looped] * n_loops)
        return model
    if loop_scales:
        looped = LoopScaledBlock(repeated, n_loops, model.embed_dim)
        model.blocks = nn.Sequential(*distinct, *[looped] * n_loops)
        return model
    if registers:
        add_registers(model, registers)
    if coverage_mask:
        model.blocks = CoverageMaskLoop(distinct, repeated, n_loops)
    elif coverage_mask_v2_eta is not None:
        model.blocks = CoverageMaskLoop(distinct, repeated, n_loops, eta_init=coverage_mask_v2_eta, rule="v2")
    elif zero_mean_value:
        looped = ZeroMeanValueBlock(repeated)
        model.blocks = nn.Sequential(*distinct, *[looped] * n_loops)
    elif cls_only_loop:
        looped = CLSOnlyBlock(repeated)
        model.blocks = nn.Sequential(*distinct, *[looped] * n_loops)
    elif concat_inject:
        if not distinct:
            raise ValueError("concat_inject needs at least one head block (its output is what gets injected)")
        looped = ConcatInjectBody(repeated, n_loops, model.embed_dim)
        model.blocks = nn.Sequential(*distinct, *[looped] * n_loops)
    else:
        model.blocks = nn.Sequential(*distinct, *[repeated] * n_loops)
    return model


def build_lora_loop(
    rank: int,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    init: str = "avg",
    block_idx: int = 0,
    lora_init: str = "svd",
    source: nn.Module | None = None,
) -> nn.Module:
    """Shared block (mean or single pretrained block) + rank-`rank` LoRA per iteration.

    `lora_init="svd"` starts each iteration's LoRA at the best rank-r fit of
    (original block i - shared block); `"zero"` starts identical to the plain shared model.
    """
    model = source if source is not None else build_baseline(num_classes, pretrained)
    originals = list(model.blocks)
    shared = _shared_block(model, init, block_idx)
    model.blocks = LoRALoopBlocks(shared, originals, rank, depth=len(originals), lora_init=lora_init)
    return model


def build_head_body_tail(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = False,
    head_blocks: int = 1,
    tail_blocks: int = 1,
    inject: bool = False,
    source: nn.Module | None = None,
    pretrained_init: bool = False,
    head_idx: int = 0,
    body_idx: int = 0,
    tail_idx: int = 11,
) -> nn.Module:
    """Head + body + tail (T9): `head_blocks` free blocks, ONE body block repeated to fill the remaining steps, then
    `tail_blocks` free blocks before the final norm and classifier. Depth (execution steps) stays 12.

    Random init by default (trained from scratch). The model's first blocks supply distinct weights: head =
    blocks[0 : head_blocks], body = blocks[head_blocks], tail = the next `tail_blocks`. head 1 / tail 1 is the T9
    design (body x10); head 1 / tail 0 is the head-only control (body x11); head 0 / tail 0 is one random block x12.
    `inject=True` feeds the head output into every body step (`src.head_body_tail.InjectedLoop`); off, the blocks are a
    plain `nn.Sequential` with the body object repeated, as in `build_iterative`.

    `pretrained_init=True` (T11) is the pretrained version of head 1 / body x10 / tail 1: see
    `_pretrained_head_body_tail`.
    """
    if pretrained_init:
        return _pretrained_head_body_tail(num_classes, head_blocks, tail_blocks, inject, source,
                                          head_idx, body_idx, tail_idx)
    model = source if source is not None else build_baseline(num_classes, pretrained)
    blocks = list(model.blocks)
    depth = len(blocks)
    repeats = depth - head_blocks - tail_blocks
    if head_blocks < 0 or tail_blocks < 0 or repeats < 1:
        raise ValueError(f"need head_blocks, tail_blocks >= 0 and at least one body step; got head {head_blocks}, "
                         f"tail {tail_blocks}, depth {depth}")
    head = blocks[:head_blocks]
    body = blocks[head_blocks]
    tail = blocks[head_blocks + 1: head_blocks + 1 + tail_blocks]
    if inject:
        model.blocks = InjectedLoop(head, body, tail, repeats)
    else:
        model.blocks = nn.Sequential(*head, *[body] * repeats, *tail)
    return model


def _pretrained_head_body_tail(
    num_classes: int,
    head_blocks: int,
    tail_blocks: int,
    inject: bool,
    source: nn.Module | None,
    head_idx: int,
    body_idx: int,
    tail_idx: int,
) -> nn.Module:
    """Pretrained head + body x10 + tail (T11): head = copy of pretrained `blocks[head_idx]`, body = copy of
    `blocks[body_idx]` (one module applied 10 times), tail = copy of `blocks[tail_idx]`.

    Each part is a `copy.deepcopy`, so head, body and tail are three distinct modules even when indices repeat (head 0 /
    body 0 gives two separate copies of block 0 that train independently). Patch embedding, CLS token, position
    embedding and final norm stay the pretrained ones; the classifier is the baseline's re-initialised 100-class head.
    """
    if head_blocks != 1 or tail_blocks != 1 or inject:
        raise ValueError(f"pretrained_init supports head 1 / tail 1 without injection only; got head {head_blocks}, "
                         f"tail {tail_blocks}, inject {inject}")
    model = source if source is not None else build_baseline(num_classes, pretrained=True)
    blocks = list(model.blocks)
    depth = len(blocks)
    for name, idx in (("head_idx", head_idx), ("body_idx", body_idx), ("tail_idx", tail_idx)):
        if not 0 <= idx < depth:
            raise ValueError(f"{name} must be in 0..{depth - 1}, got {idx}")
    head, body, tail = (copy.deepcopy(blocks[idx]) for idx in (head_idx, body_idx, tail_idx))
    model.blocks = nn.Sequential(head, *[body] * (depth - 2), tail)
    return model


def build(name: str, **kwargs) -> nn.Module:
    builders = {
        "baseline": build_baseline,
        "scratch": build_scratch,
        "iterative": build_iterative,
        "lora": build_lora_loop,
        "unroll": build_unrolled,
        "hbt": build_head_body_tail,
    }
    if name not in builders:
        raise ValueError(f"unknown model {name!r}; choose from {list(builders)}")
    return builders[name](**kwargs)
