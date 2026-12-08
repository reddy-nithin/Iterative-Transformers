# T46 · What stops changing after loop 4? Per-loop CLS change and per-image right/wrong (no training)

**From:** advisor meeting 2026-12-01 (Dr. Uddin). Notion task: https://app.notion.com/p/42a38c73470581789f6be1fcebeb64bc

## Goal
Accuracy stops rising after about 4 loops (2+4 = 2+10; 3+4 is about 3+8). Dr. Uddin asked what stops changing after
loop 4 that would need to move for higher accuracy, on the random-loop "2+1*" model (one set of 3 blocks, the third
looped any number of times). He also asked whether hard images need more loops, and suggested a stopping rule: stop
when the CLS change falls below a small epsilon, possibly smoothed with an exponential moving average (EMA).

T31-a already is a 2+1* model (trained with a random loop count per batch: mean about 10.5, max 20), so this task
trains nothing. It only runs the saved models loop by loop and measures.

## Setup
| Model | Checkpoint (`/storage/INSLAB/Data/nrs3qy/checkpoints/itertf/`) | Loops measured | Why |
|---|---|---|---|
| T31-a (2+1*, random loops) | `T31-a_random_loops.pt` | 1..20 | main subject |
| T11-d (2+10, fixed) | `T11-d_unroll_n3_30ep.pt` | 1..20 | contrast: breaks after its trained depth |
| T36-b (2+4) | `T36-b_2p4_30ep.pt` | 1..12 | the plateau after 4 on 2+4 |
| T39-f (3+4) | `T39-f_3p4_30ep.pt` | 1..12 | the plateau on our best looped model |

Data: full CIFAR-100 test set (10,000 images, eval transform, fp32, eval mode). The 5,000 held-out train images of
T43 (`tasks/T43_cls_gate/heldout_train_idx.json`) are used only to pick the epsilon cutoff.

## Method
x_t = all tokens after the t-th pass of the looped block (x_0 = what enters the first pass). Per loop t, per image:
1. **CLS update** d_t = x_t[:,0] − x_(t−1)[:,0]: its size |d_t|; the **relative change** rel_cls = |d_t| / |x_(t−1)[:,0]|;
   cos(d_t, d_(t−1)) (does the push keep the same direction?); z_step = 1 − cos(z_t, z_(t−1)) with
   z_t = final_norm(x_t)[:,0], the vector the classifier actually reads.
2. **Who moves CLS:** d_t = a_t + m_t (attention part and MLP part of the CLS row, T19's `split_cls_update`);
   |a_t|, |m_t|, cos(a_t, m_t) (close to −1 = the two parts cancel). Check: |a_t + m_t − d_t| under 1e-4.
3. **Image tokens:** patch_rel = mean over the 196 patches of |patch change| / |patch|.
4. **Prediction:** top-1, share of images whose predicted class changes, KL(p_t ‖ p_(t−1)) (how much the predicted
   probabilities shift), and right/wrong for every image at every loop (stored).
5. **Difficulty groups** by e = the first loop at which the image is right (T35): 1, 2, 3, 4, 5+, never. Per group:
   rel_cls per loop, and answers fixed / broken after loop 4.
6. **Epsilon rule (Dr. Uddin):** stop each image at the first loop t ≥ 2 with rel_cls_t < eps; a second version uses
   an EMA of rel_cls (beta 0.5). The cutoff is the held-out pick (1st to 99th percentile grid, T43 `sweep`); it is
   scored on test against the **best mix of fixed depths** (T43's corrected bar).

Code reuses `src/per_loop_readout.py` (`split_loop`, `embed`), T19 `decompose.py` (`split_cls_update`,
`check_plain_block`), T35 `halting.py` (`first_correct_loop`) and T43 `exit_rule.py` (`load_trained`, `eval_loader`,
`heldout_indices`, `sweep`, `oracle_points`, `scoreboard_plot`).

## Decision rules (fixed before running)
- **Q1, what stops after loop 4:** a quantity has "stopped" if its loop-5 value is under 10% of its loop-2 value.
  Quantities: rel_cls, |d|, |a|, |m|, patch_rel, z_step, flip share, KL.
- **Q2, do hard images need more loops (T31-a):** hard = wrong at loop 4, easy = right at loop 4. "Yes" if the hard
  images' mean rel_cls over loops 6 to 10 is at least 2× the easy ones' AND more hard images are right at loop 10
  than easy images are wrong at loop 10. "No" if neither holds. Otherwise "mixed", with the numbers.
  _Spec fix (Mac Claude, 2026-12-07, before any run): the vault spec grouped by e ≥ 5 for this test, but an image with
  e ≥ 5 is wrong→right after loop 4 by definition, so the flip test would always pass. Grouping by status at loop 4
  uses no later correctness. The e groups stay for the descriptive plot._
- **Q3, does the epsilon rule work:** test gain over the best fixed-depth mix, cutoff picked on held-out images,
  > 0.8 pt (the seed spread) = "worth a trained version"; otherwise "no effect".
- **Sanity gates:** T31-a and T11-d per-loop top-1 = T31 `depth_sweep.json` within 0.05 pt; T36-b and T39-f top-1 at
  loop 4 = their logged `final_test_acc` within 0.05 pt (up to 0.15 pt is reported as an fp32-vs-AMP note);
  split error under 1e-4. A failed gate stops the run.

## Predictions (written before running)
(low confidence)
- On T31-a, rel_cls falls by more than 80% from loop 2 to loop 5.
- Patch tokens keep changing more than CLS after loop 4.
- Attention and MLP updates partly cancel (cos < −0.3) from loop 5 on.
- Hard images keep moving longer, but late fixes and breaks are about balanced (Q2 mixed).
- The epsilon rule gains under 0.8 pt (no effect).
- On T11-d the CLS change grows again after loop 10, matching its fall from 74.1 to 48.7 by loop 20.

## Run
    (PYTHONPATH=. .venv/bin/python -m pytest tasks/T46_what_stops_after_loop4 -q)
    CUDA_VISIBLE_DEVICES=N SMOKE=1 bash tasks/T46_what_stops_after_loop4/run.sh   # 500 images, results/smoke
    CUDA_VISIBLE_DEVICES=N bash tasks/T46_what_stops_after_loop4/run.sh           # full run + MLflow

Outputs: `results/cls_change_<model>.json`, `results/cls_change.log`, the plots listed in `plot.py`; per-loop tensors
in `/storage/INSLAB/Data/nrs3qy/itertf-runs/checkpoints/T46_<model>_per_loop.pt`; MLflow runs `T46-<model>`
(experiment itertf-tasks, tags task=T46, wave=5, purpose=analysis).

## Results
Run 2026-12-07 on GPU 0, commit 38d6d43, about 2 minutes for all 4 models (forward passes only). Numbers from
`results/cls_change_<model>.json`. MLflow (itertf-tasks): T46-T31-a 4a958957555e490d98a918f5a010d393, T46-T11-d
880942a8690c4ac79072f3ba99f0b9c2, T46-T36-b 1b1e6015bac04417aeddae0c3ac8c01c, T46-T39-f 3b1619ee01644e77af8765b098eeb77a.

**Sanity gates: all passed.** Per-loop top-1 equals T31 `depth_sweep.json` exactly for T31-a and T11-d (max diff
0.00); T36-b 73.78 vs logged 73.77, T39-f 77.99 vs 77.99. Largest |a + m − d| = 7.2e-6 (limit 1e-4).
Full test suite: 488 passed (478 + 10 new).

### T31-a (2+1*), per loop (CIFAR-100 test, 10,000 images)
| Loop | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 15 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| Top-1 (%) | 23.38 | 57.96 | 68.29 | 70.91 | 71.54 | 71.78 | 72.08 | 71.77 | 70.94 | 70.45 |
| CLS change, relative | 0.589 | 0.739 | 0.697 | 0.426 | 0.275 | 0.194 | 0.117 | 0.083 | 0.050 | 0.037 |
| Classifier's view turns (1 − cos z) | 0.254 | 0.288 | 0.125 | 0.030 | 0.0099 | 0.0045 | 0.0017 | 0.0009 | 0.0004 | 0.0002 |
| Images whose answer changes (%) | n/a | 69.5 | 25.2 | 9.0 | 5.4 | 3.3 | 1.7 | 1.3 | 0.8 | 0.7 |
| Attention part size \|a\| | 5.78 | 5.73 | 5.38 | 4.49 | 3.91 | 3.52 | 3.10 | 2.91 | 2.78 | 2.77 |
| MLP part size \|m\| | 4.12 | 5.29 | 5.64 | 4.51 | 3.92 | 3.62 | 3.32 | 3.19 | 3.06 | 3.02 |
| cos(a, m) | −0.15 | −0.40 | −0.40 | −0.33 | −0.36 | −0.42 | −0.54 | −0.63 | −0.75 | −0.79 |
| cos(this update, last update) | n/a | 0.24 | 0.40 | 0.78 | 0.94 | 0.98 | 0.995 | 0.997 | 0.999 | 0.999 |
| Patch change, relative | 0.850 | 0.618 | 0.425 | 0.313 | 0.228 | 0.172 | 0.109 | 0.080 | 0.050 | 0.039 |
| Fixed / broken this loop | 0 / 0 | 3742 / 284 | 1262 / 229 | 406 / 144 | 178 / 115 | 101 / 77 | 49 / 51 | 34 / 39 | 16 / 27 | 12 / 21 |

**Q1 (what stops after loop 4): only what the classifier reads stops; the vectors keep moving.** By the 10% rule,
the stopped quantities are the classifier-side ones: the direction of the normed CLS (loop 5 = 3% of loop 2), the
answer flips (8%) and the KL between loops (1%). Still moving: the raw CLS (37% of its loop-2 relative change), the
update size (74%), the attention and MLP parts (68% and 74%) and the patch tokens (37%). Two things explain how CLS
can move without the answer moving:
1. After loop 4, every update points the same way as the last one (cos 0.94 at loop 5, 0.997 at loop 10). CLS keeps
   sliding along one fixed line, which mostly changes its length. The final LayerNorm removes length, so the
   classifier sees almost nothing (T27 found the same thing: "late loops change CLS length, not direction").
2. Attention and MLP stay large (about 3 each) but cancel more and more (cos(a, m) −0.36 at loop 5, −0.79 at
   loop 20). The block still does a lot of work each loop, and most of it undoes itself.
Size: **big** (10,000 images, deterministic, same picture on every quantity), but this is one model and one seed.

**Q2 (do hard images need more loops?): mixed, leaning no.** Images still wrong at loop 4 (2,909) move exactly as much
over loops 6 to 10 as images already right (relative change 0.127 vs 0.128, ratio 0.995, rule: 2.0). By loop 10, 428
hard images are fixed and 342 easy images are broken, a net +0.86 pt. Every difficulty group, including the 1,918
images that are never right, follows the same curve of CLS change (`T31-a_groups.png`). The loop does not give hard
images extra effort; it stalls on them at the same time, and late fixes are mostly cancelled by late breaks.
Size: **no effect** for "extra effort"; the +0.86 pt net gain is at the noise level (seed spread 0.8).

**Q3 (Dr. Uddin's epsilon rule): no effect.** The cutoff picked on held-out images (relative change < 0.253) stops at
5.80 loops on average with 71.73% test top-1: −0.03 pt against the best mix of fixed depths. The EMA version: 72.08%
at 7.31 loops, −0.01 pt. The rule is reasonable (it stops where accuracy stops), but it adds nothing over stopping
every image at the same loop. That fits Q2: images do not differ in when they stop changing.

### Fixed-depth models (contrast)
| Model | Top-1 at trained depth | Top-1 at loop 12 | CLS change at trained depth → loop 12 | cos(a, m) at loop 12 |
|---|---|---|---|---|
| T11-d 2+10 | 74.12 (loop 10) | 71.96 (loop 20: 48.69) | 0.178 → 0.140 (loop 20: 0.084) | −0.62 |
| T36-b 2+4 | 73.78 (loop 4) | 4.65 | 1.042 → 0.243 | −0.70 |
| T39-f 3+4 | 77.99 (loop 4) | 36.02 | 0.713 → 0.143 | −0.57 |

Fixed-depth models do NOT settle at their trained depth: CLS change peaks there (T36-b 1.04, T39-f 0.88 at loop 3)
and the classifier's view keeps turning after it (T39-f 0.12 at loop 4, 0.055 at loop 5, versus 0.010 for T31-a),
so extra loops walk them away from the answer (T36-b falls to 4.65% by loop 12). Only random-loop training (T31-a)
produces a model whose readout comes to rest.

### Predictions vs results
- rel CLS change falls by more than 80% from loop 2 to 5: **wrong**, it falls 63%. The classifier's view falls 97%.
- Patch tokens keep changing more than CLS after loop 4: **wrong**, they change at about the same rate (0.228 vs
  0.275 at loop 5, 0.080 vs 0.083 at loop 10).
- Attention and MLP cancel (cos < −0.3) from loop 5: **right** (−0.36, down to −0.79).
- Hard images keep moving longer, flips balanced (Q2 mixed): **half right**. They do not move longer, but the
  verdict is mixed and the flips are close to balanced (428 vs 342).
- Epsilon rule gains under 0.8 pt: **right** (−0.03).
- T11-d's CLS change grows again after loop 10: **wrong**. It keeps shrinking (0.178 → 0.084), yet accuracy falls
  from 74.1 to 48.7, because its classifier view keeps turning (1 − cos z 0.013 at loop 10, still 0.003 at loop 20).

### Plots
- `rel_cls_by_model.png`. **How to read this:** x = loop number; y = how far CLS moved in that loop relative to its
  size (log scale, so each grid step is 10x). One line per model; dotted lines mark trained depths (4 and 10). Good
  settling looks like a line that keeps falling. Takeaway: T31-a's change falls fastest after loop 3; fixed models
  peak at their trained depth.
- `T31-a_attn_mlp.png`. **How to read this:** left, the size of the attention part, the MLP part and their sum
  (log scale); right, the cosine between the two parts (−1 = opposite directions). Takeaway: the parts stay near 3
  while their sum keeps shrinking, because they increasingly cancel.
- `T31-a_cls_vs_patch.png`. **How to read this:** relative change per loop for CLS, for the image patch tokens, and
  for the direction the classifier reads (log scale). Takeaway: CLS and patches move at about the same rate; the
  classifier's direction drops about 30x faster.
- `T31-a_groups.png`. **How to read this:** one line per difficulty group (first loop at which the image is right).
  Lines on top of each other = every group moves alike. Takeaway: hard and never-right images stall exactly when
  easy ones do.
- `T31-a_flips.png`. **How to read this:** green = images fixed at that loop, red = images broken (log scale).
  Takeaway: fixes outnumber breaks until loop 7; from loop 8 on breaks are as common or more common.
- `T31-a_heatmap.png`. **How to read this:** one row per image (500 random test images), one column per loop;
  green = right, red = wrong; sorted by the first loop right. Takeaway: almost every image that will ever be right
  is right by loop 4; later loops only add thin flickers.
- `scoreboard_<model>_<rule>.png`. **How to read this:** x = mean loops per image, y = test top-1. Orange = the best
  mix of fixed depths (the bar), blue = the epsilon rule at each cutoff, red star = the held-out pick. Takeaway: the
  rule sits on the bar, never above it.

- `T31-a_cls_arrows.png` (added 2026-12-08, `cls_arrows.py`). **How to read this:** each arrow is CLS after one
  loop, median over the 10,000 test images; the dashed line is the loop-20 direction and each angle to it is the real
  median angle (192-d vectors drawn flat on one plane). Left: arrow length = raw CLS length; right: length removed
  (what the classifier reads after the final LayerNorm). Red = loops 1 to 4. Takeaway: loops 1 to 4 turn CLS 30 to
  45 degrees each; from loop 5 it turns 8, then about 2 degrees per loop, always the same way (about 31 degrees in
  total from loop 5 to 20), while its length grows from 16 at loop 4 to 51 at loop 20. So "freezes" overstates it:
  the direction slows to a crawl. Numbers: `results/cls_arrows_T31-a.json`.
- `T31-a_cls_angle_length.png`. **How to read this:** left, degrees the classifier view turns per loop; right, raw CLS
  length per loop; line = median image, band = middle 80%. Takeaway: turning collapses after loop 4, length keeps
  climbing.

- `T31-a_cls_video.mp4` / `.gif` (added 2026-12-08; `cls_video_data.py` on GPU, then `cls_video.py`). 16 s, loops 0
  to 10, one typical test image (index 8339, a lamp; its per-loop turns match the median image). **How to read this:**
  panel 1 = raw CLS arrow on the plane that keeps 98% of its path; panel 2 = classifier view (length removed), angle
  = real angle to the loop-10 direction; panel 3 = the attention part, MLP part and their sum for that loop, exact in
  their own plane, dashed = CLS direction; panel 4 = degrees turned per loop vs the median image. Takeaway: in loops 1
  to 4 the update points 136 to 45 degrees away from CLS and turns it; from loop 5 it points 28 to 34 degrees from CLS
  and mostly lengthens it (15.6 at loop 4 to 33.1 at loop 10), while cos(attention, MLP) goes -0.34 to -0.64.

### Answer
**After loop 4 the CLS vector keeps moving, but along one fixed line and with attention and MLP increasingly
cancelling, so the direction the classifier reads slows to a crawl (about 8 degrees at loop 5, 2 by loop 10) and answers almost stop changing. Hard images stall at the same
time as easy ones, which is why "stop when CLS stops changing" (and every other per-image rule so far) ties fixed
depth.** For Dr. Uddin's question "what would need to move": the late loops need to turn the normed CLS direction,
not lengthen it; right now they only lengthen it.
