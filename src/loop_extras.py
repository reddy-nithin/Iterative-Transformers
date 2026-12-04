"""Room for the loop to differ from loop to loop (T45): per-loop scales (a) or register tokens (b).

(a) Loop-number scales (Raptor depth scaling, App. A.3). A tiny MLP turns the loop number t into three scale vectors:
        [s_attn, s_mlp, s_out] = 1 + MLP(t / 10),  MLP = Linear(1, 16) -> GELU -> Linear(16, 3 * dim)
    The last layer starts at zero, so every scale starts at exactly 1 and the model starts as the plain loop. The block,
    in timm's pre-norm form:  h = x + s_attn * attn(norm1(x));  out = s_out * (h + s_mlp * mlp(norm2(h))).
    New parameters for dim 192: 16 + 16 + 16 * 576 + 576 = 9,824. The module counts its calls to know t and resets
    after `n_loops` calls (code that runs the loop by hand calls `reset()` first, as for `ConcatInjectBody`).
(b) Registers (DINOv2). `count` learned tokens, init N(0, 0.02), appended after the patch tokens once the position
    embedding has been added (registers get none). They pass through every block and are dropped by the head, which
    reads token 0 (CLS) only. Installed by wrapping `model.patch_drop`, which timm applies right after `_pos_embed`.
"""
import torch
from torch import nn

LOOP_INPUT_SCALE = 10.0  # the MLP input is t / 10
SCALE_HIDDEN = 16
REGISTER_INIT_STD = 0.02


class LoopScaledBlock(nn.Module):
    """The repeated timm `Block` with per-loop scales s_attn, s_mlp, s_out from the loop number."""

    def __init__(self, block: nn.Module, n_loops: int, dim: int):
        super().__init__()
        if n_loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
        self.block = block
        self.n_loops = n_loops
        self.dim = dim
        self.scale_mlp = nn.Sequential(nn.Linear(1, SCALE_HIDDEN), nn.GELU(), nn.Linear(SCALE_HIDDEN, 3 * dim))
        with torch.no_grad():
            self.scale_mlp[2].weight.zero_()
            self.scale_mlp[2].bias.zero_()
        self.calls = 0

    def reset(self) -> None:
        """Start a new pass at loop 1."""
        self.calls = 0

    def scales(self, loop: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(s_attn, s_mlp, s_out), each (dim,), for loop number `loop` (1-based)."""
        t = torch.full((1, 1), loop / LOOP_INPUT_SCALE, device=self.scale_mlp[0].weight.device)
        out = 1.0 + self.scale_mlp(t).squeeze(0)
        return out[: self.dim], out[self.dim: 2 * self.dim], out[2 * self.dim:]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        s_attn, s_mlp, s_out = self.scales(self.calls)
        if self.calls == self.n_loops:
            self.reset()
        block = self.block
        h = x + s_attn * block.drop_path1(block.ls1(block.attn(block.norm1(x))))
        return s_out * (h + s_mlp * block.drop_path2(block.ls2(block.mlp(block.norm2(h)))))


class RegisterAppend(nn.Module):
    """Runs the model's own `patch_drop`, then appends the learned register tokens at the end of the sequence."""

    def __init__(self, patch_drop: nn.Module, count: int, dim: int):
        super().__init__()
        if count < 1:
            raise ValueError(f"register count must be >= 1, got {count}")
        self.patch_drop = patch_drop
        self.registers = nn.Parameter(torch.randn(1, count, dim) * REGISTER_INIT_STD)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_drop(x)
        return torch.cat([x, self.registers.expand(x.shape[0], -1, -1).to(x.dtype)], dim=1)


def add_registers(model: nn.Module, count: int) -> nn.Module:
    """Give `model` (timm ViT, token pooling) `count` register tokens; returns the same model."""
    if getattr(model, "global_pool", None) != "token":
        raise ValueError("registers need a model whose head reads token 0 only (global_pool='token')")
    model.patch_drop = RegisterAppend(model.patch_drop, count, model.embed_dim)
    return model
