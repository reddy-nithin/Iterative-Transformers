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
_Pending._
