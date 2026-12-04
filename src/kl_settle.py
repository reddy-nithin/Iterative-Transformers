"""KL settle term (T42, Dr. Uddin's idea): train each loop's prediction to already look like the next loop's.

    loss = CE(final loop) + lambda * mean over t = 2..L of KL(stopgrad(p_t) || p_(t-1))

p_t = softmax of the loop-t readout (`src.per_loop_readout.per_loop_logits`). The later loop is the detached target,
so the earlier loop is pulled toward the later one, never the reverse (the last loop is the most accurate). Temperature
1, computed in float32 under AMP.
"""
import torch
import torch.nn.functional as F
from torch import nn

from src.per_loop_readout import per_loop_logits


def kl_settle_term(logits_per_loop: list[torch.Tensor]) -> torch.Tensor:
    """Mean over t = 2..L of KL(stopgrad(p_t) || p_(t-1)), batch-mean KL per pair."""
    if len(logits_per_loop) < 2:
        raise ValueError("the KL settle term needs at least 2 loops")
    terms = [F.kl_div(F.log_softmax(earlier.float(), dim=-1), F.softmax(later.float(), dim=-1).detach(),
                      reduction="batchmean")
             for earlier, later in zip(logits_per_loop[:-1], logits_per_loop[1:])]
    return torch.stack(terms).mean()


def forward_kl_settle(model: nn.Module, x: torch.Tensor, y: torch.Tensor, criterion: nn.Module,
                      weight: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """T42 step: (final logits, loss, final CE, {"train_kl_settle": unweighted KL term (detached)})."""
    logits_per_loop = per_loop_logits(model, x)
    logits = logits_per_loop[-1]
    ce_final = criterion(logits, y)
    kl = kl_settle_term(logits_per_loop)
    return logits, ce_final + weight * kl, ce_final, {"train_kl_settle": kl.detach()}
