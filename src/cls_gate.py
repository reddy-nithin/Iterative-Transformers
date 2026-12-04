"""Learned gate on the CLS update of the looped block (T43, Dr. Uddin's "evidence collection factor").

Inside one loop, with x = CLS entering the loop:
    a = attention change, h = x + a;  m = MLP change computed from h  (normal block output = x + a + m)
    alpha = sigmoid(w . layernorm(x) + b)   parameter-free layernorm; one value per image per loop
    literal:  new CLS = (1 - alpha) * h + alpha * m     (his formula as written)
    whole:    new CLS = x + alpha * (a + m)             (alpha scales the whole loop change)
    mlp_only: new CLS = x + a + alpha * m               (alpha scales only the MLP part)
Patch tokens always get the normal update. w (dim numbers) starts at 0 and b at `bias` (+3: alpha about 0.95), shared
across loops: dim + 1 new parameters (193 for ViT-Tiny).

The module is called once per loop. It counts its calls to know the loop number (reset every `n_loops` calls), adds
mean alpha per loop over training batches (`alpha_stats`), and appends every alpha (B,) to `trace` when `trace` is a
list (analysis scripts).
"""
import torch
import torch.nn.functional as F
from torch import nn

CLS_GATES = ("none", "literal", "whole", "mlp_only")


def block_changes(block: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(attention change a, MLP change m) of one timm `Block` (timm 1.0.30), so that block(x) = x + a + m."""
    a = block.drop_path1(block.ls1(block.attn(block.norm1(x))))
    m = block.drop_path2(block.ls2(block.mlp(block.norm2(x + a))))
    return a, m


def gated_cls(mode: str, x: torch.Tensor, a: torch.Tensor, m: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """New CLS row (B, 1, C) for gate `mode`; x, a, m are the CLS rows, alpha is (B, 1, 1)."""
    if mode == "literal":
        return (1 - alpha) * (x + a) + alpha * m
    if mode == "whole":
        return x + alpha * (a + m)
    if mode == "mlp_only":
        return x + a + alpha * m
    raise ValueError(f"unknown cls gate {mode!r}; choose from {list(CLS_GATES[1:])}")


class GatedCLSBlock(nn.Module):
    """Wraps the repeated timm `Block`; the CLS row gets the gated update, patch rows the normal one."""

    def __init__(self, block: nn.Module, mode: str, n_loops: int, dim: int, bias: float):
        super().__init__()
        if mode not in CLS_GATES[1:]:
            raise ValueError(f"unknown cls gate {mode!r}; choose from {list(CLS_GATES[1:])}")
        if n_loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
        self.block = block
        self.mode = mode
        self.n_loops = n_loops
        self.gate_w = nn.Parameter(torch.zeros(dim))
        self.gate_b = nn.Parameter(torch.tensor(float(bias)))
        self.calls = 0
        self.forced_alpha: float | None = None  # tests only: replace alpha by a constant
        self.trace: list[torch.Tensor] | None = None
        self.register_buffer("alpha_sum", torch.zeros(n_loops), persistent=False)
        self.register_buffer("alpha_count", torch.zeros(n_loops), persistent=False)

    def alpha(self, cls: torch.Tensor) -> torch.Tensor:
        """(B, 1, 1) gate value for the CLS rows `cls` (B, 1, C) entering this loop."""
        if self.forced_alpha is not None:
            return torch.full_like(cls[..., :1], self.forced_alpha)
        normed = F.layer_norm(cls.float(), (cls.shape[-1],))
        return torch.sigmoid(normed @ self.gate_w.float().unsqueeze(-1) + self.gate_b.float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        loop = self.calls % self.n_loops
        self.calls += 1
        a, m = block_changes(self.block, x)
        alpha = self.alpha(x[:, :1])
        if self.training:
            self.alpha_sum[loop] += alpha.detach().mean()
            self.alpha_count[loop] += 1
        if self.trace is not None:
            self.trace.append(alpha.detach().flatten())
        normal = x + a + m
        cls = gated_cls(self.mode, x[:, :1], a[:, :1], m[:, :1], alpha).to(normal.dtype)
        return torch.cat([cls, normal[:, 1:]], dim=1)

    def alpha_stats(self, reset: bool = True) -> dict[str, float]:
        """{"alpha_mean_l01": ..., ...}: mean alpha per loop over the training batches since the last reset."""
        means = (self.alpha_sum / self.alpha_count.clamp(min=1)).tolist()
        stats = {f"alpha_mean_l{t:02d}": round(v, 5) for t, v in enumerate(means, 1)}
        if reset:
            self.alpha_sum.zero_()
            self.alpha_count.zero_()
        return stats


def find_gate(model: nn.Module) -> GatedCLSBlock | None:
    """The gated looped block of `model`, or None if the model has no CLS gate."""
    for module in model.modules():
        if isinstance(module, GatedCLSBlock):
            return module
    return None
