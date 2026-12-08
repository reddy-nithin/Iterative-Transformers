"""T46 extra: data for the CLS-direction video (T31-a, loops 0 to 10).
Saves, for one typical test image, its raw CLS x_t (t = 0..10), the attention and MLP parts a_t, m_t of each CLS
update, the angle of its normed CLS to the loop-10 direction, and per-loop numbers over all 10,000 test images.
Typical image = right at loop 10 and closest to the median image on degrees turned per loop and on CLS length.

Run from the repo root:
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venv/bin/python tasks/T46_what_stops_after_loop4/cls_video_data.py
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TASK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TASK_DIR))
from cls_change import MODELS, OLD_CKPT_DIR, eval_loader, load_trained  # noqa: E402
from decompose import split_cls_update  # noqa: E402  (T19, on the path via cls_change)

from src.per_loop_readout import embed, split_loop  # noqa: E402

LOOPS = 10


def degrees(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.rad2deg(torch.arccos(F.cosine_similarity(a, b, dim=-1).clamp(-1.0, 1.0)))


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_trained(OLD_CKPT_DIR / MODELS["T31-a"]["checkpoint"], device).float().eval()
    head, body, _, _ = split_loop(model)
    loader = eval_loader(model, "validation", "data", 250, 4, None)
    xs, zs, as_, ms, preds, labels = [], [], [], [], [], []
    for images, targets in loader:
        x = embed(model, images.to(device))
        for block in head:
            x = block(x)
        bx, bz, ba, bm, bp = [x[:, 0].cpu()], [model.norm(x)[:, 0].cpu()], [], [], []
        for _ in range(LOOPS):
            parts = split_cls_update(body, x)
            x = body(x)
            normed = model.norm(x)
            bx.append(x[:, 0].cpu())
            bz.append(normed[:, 0].cpu())
            ba.append(parts["a"].cpu())
            bm.append(parts["m"].cpu())
            bp.append(model.forward_head(normed).argmax(-1).cpu())
        xs.append(torch.stack(bx)); zs.append(torch.stack(bz)); as_.append(torch.stack(ba))
        ms.append(torch.stack(bm)); preds.append(torch.stack(bp)); labels.append(targets)
    x, z, a, m = (torch.cat(v, 1) for v in (xs, zs, as_, ms))       # (L+1 or L, N, D)
    pred, label = torch.cat(preds, 1), torch.cat(labels)            # (L, N), (N,)
    turn = degrees(z[1:], z[:-1])                                   # (L, N), loop t vs t-1
    length = x.norm(dim=-1)                                         # (L+1, N)
    to_final = degrees(z, z[-1:].expand_as(z))                      # (L+1, N)
    flips = (pred[1:] != pred[:-1]).float().mean(1) * 100           # loops 2..L
    acc = (pred == label).float().mean(1) * 100

    med_turn, med_len = turn.median(1).values, length.median(1).values
    score = ((turn - med_turn[:, None]).abs() / med_turn[:, None]).mean(0) + \
            ((length - med_len[:, None]).abs() / med_len[:, None]).mean(0)
    score[pred[-1] != label] = float("inf")
    i = int(score.argmin())
    d = x[1:, i] - x[:-1, i]
    print("chosen image", i, "label", int(label[i]), "first right at loop",
          int((pred[:, i] == label[i]).float().argmax()) + 1, "score", float(score[i]))
    print("turn deg", [round(float(v), 1) for v in turn[:, i]])
    print("median turn", [round(float(v), 1) for v in med_turn])
    print("length", [round(float(v), 1) for v in length[:, i]])
    print("split err", float((a[:, i] + m[:, i] - d).abs().max()))
    np.savez(TASK_DIR / "results" / "cls_video_T31-a.npz", image_index=i, label=int(label[i]),
             x=x[:, i].numpy(), a=a[:, i].numpy(), m=m[:, i].numpy(), pred=pred[:, i].numpy(),
             turn_deg=turn[:, i].numpy(), to_final_deg=to_final[:, i].numpy(), length=length[:, i].numpy(),
             median_turn_deg=med_turn.numpy(), median_length=med_len.numpy(),
             flips_pct=flips.numpy(), acc_pct=acc.numpy())
    print("saved")


if __name__ == "__main__":
    main()
