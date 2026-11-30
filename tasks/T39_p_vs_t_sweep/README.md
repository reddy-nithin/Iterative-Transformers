# T39 · Does more loop time help when memory is fixed? Loop-count sweep at 3 and 4 blocks

From: advisor meeting 2026-11-19
Notion: https://notion.so/41d38c734705811bb475d6a76de9d6c3

## Goal
Dr. Uddin split a model's cost into two axes: **P** = parameters (how many DISTINCT blocks are stored, i.e. memory) and
**T** = time (how many block passes run per image). In a normal ViT they grow together (12 blocks = 12 passes); looping
separates them, because extra loops add T but not P. This task holds P fixed and varies only the loop count r, at two
parameter budgets (3 blocks = "3W", 4 blocks = "4W"), to measure what extra time buys.
- If 2+1 is close to 2+10, looping adds little. If accuracy rises then flattens, the flat point says how many loops
  are worth paying for.
- Comparing the 3W and 4W lines at equal T gives the "exchange rate" between one extra block and extra loops.

**Notation "h+r":** h distinct pretrained blocks B0..B(h-1), then pretrained block B(h) applied r times, no tail,
readout = classifier(final_norm(x)[:, 0]). P = h+1 blocks, T = h+r passes. T11-d is 2+10 (3W, T = 12).

## Runs
Recipe identical to T11-d: pretrained timm `vit_tiny_patch16_224`, CIFAR-100 224 px, AdamW lr 5e-4 all params,
wd 0.05, 1 warmup epoch + cosine over 30 epochs, label smoothing 0.1, batch 128, AMP, seed 0, loss at the last loop
only, nothing frozen. Each run differs from T11-d ONLY in h and r, during training and at test.

h+r is built with the existing flags `--unique-blocks (h+1) --body-loops r` (`--unique-blocks n` keeps pretrained
blocks 0..n-2 distinct and loops block n-1; `--body-loops` is T36's fixed loop count). No new code in `src/`.

| Run | Layout | Flags (`--model unroll` plus) | P | Params | T | Checkpoint |
|---|---|---|---|---|---|---|
| T39-a | 2+2 | `--unique-blocks 3 --body-loops 2` | 3W | 1,539,940 | 4 | `T39-a_2p2_30ep.pt` |
| T39-b | 2+8 | `--unique-blocks 3 --body-loops 8` | 3W | 1,539,940 | 10 | `T39-b_2p8_30ep.pt` |
| T39-c | 2+16 | `--unique-blocks 3 --body-loops 16` | 3W | 1,539,940 | 18 | `T39-c_2p16_30ep.pt` |
| T39-d | 3+1 | `--unique-blocks 4 --body-loops 1` | 4W | 1,984,804 | 4 | `T39-d_3p1_30ep.pt` |
| T39-e | 3+2 | `--unique-blocks 4 --body-loops 2` | 4W | 1,984,804 | 5 | `T39-e_3p2_30ep.pt` |
| T39-f | 3+4 | `--unique-blocks 4 --body-loops 4` | 4W | 1,984,804 | 7 | `T39-f_3p4_30ep.pt` |
| T39-g | 3+8 | `--unique-blocks 4 --body-loops 8` | 4W | 1,984,804 | 11 | `T39-g_3p8_30ep.pt` |

Checkpoints go to `/storage/INSLAB/Data/nrs3qy/checkpoints/itertf/`. Reused, NOT rerun here: 2+1 and 2+4 (T36-a,
T36-b), 2+10 (T11-d, 74.11 seed 0), 3+9 (T18 n = 4, 77.45; `--unique-blocks 4` with the default fill of 9 loops).

Params follow the formula 205,348 + P × 444,864 (one ViT-Tiny block = 444,864; everything else = patch embedding
147,648 + CLS 192 + position embedding 37,824 + final_norm 384 + classifier 19,300).

    PYTHONPATH=. .venv/bin/python -m pytest tasks/T39_p_vs_t_sweep -q -s                  # layout test
    CUDA_VISIBLE_DEVICES=N SMOKE=1 bash tasks/T39_p_vs_t_sweep/run.sh T39-c               # 1 epoch, --subset 512
    CUDA_VISIBLE_DEVICES=N bash tasks/T39_p_vs_t_sweep/run.sh T39-c                       # one full run
    tmux new-session -d -s itertf-T39-queue "bash tasks/T39_p_vs_t_sweep/queue.sh"        # all 7, GPUs 0 and 1

`queue.sh` runs the 7 trainings on GPUs 0 and 1 only (GPUs 2 and 3 are kept for T40), one tmux session per run
(`itertf-T39-x-<date>`), longest first (c, g, b, f, e, a, d). A GPU takes the next run only when its previous run has
ended and it shows under 1 GB in use. Log: `results/queue.log`; exit codes: `results/T39-x.exit`.

**Test** (`test_t39_layouts.py`, 21 checks, random weights, no download): for each of the 7 layouts the param count
equals the formula (3W = 1,539,940, 4W = 1,984,804; printed), the looped block is called exactly r times (forward
hook), and the command-line flags combine as `run.sh` uses them.

**Smoke tests (2026-11-20, 1 epoch, `--subset 512`, batch 128):** T39-c (2+16) on GPU 0: 1,539,940 params, 3.73 GFLOPs,
peak GPU memory about 3.8 GB of 16 GB, so batch 128 fits and no gradient accumulation is needed. T39-d (3+1) on GPU 1:
1,984,804 params, 0.87 GFLOPs. Both exit 0.

**GFLOPs** are forward FLOPs per 224-px image from `src/metrics.py:count_gflops` (torch `FlopCounterMode`), logged by
every training run on CUDA on this server, the same counter and device as T36. Reused values: 2+1 0.67, 2+4 1.28,
2+10 2.51, 3+9 2.51.

## Decision rules (fixed in advance)
- "Looping buys X pt at 3W" with X = top-1(2+10) − top-1(2+1); same for 4W with 3+9 − 3+1.
- "Saturation loop count": for each line, the smallest r whose top-1 is within 0.8 pt of that line's best.
- "Exchange rate at T = 4": top-1(3+1) − top-1(2+2) (same time, one more block). Also report 3+8 (T = 11) vs 2+8
  (T = 10) and say the T values differ by 1.
- If X < 2 pt at 3W, write: "Looping adds little at a fixed parameter budget on this model."
- Seed spread is 0.3 to 0.8 pt (T15): a one-seed difference under 0.8 pt is not an effect.

## Predictions (written before running)
2+2 64 to 69; 2+8 73 to 74.5; 2+16 73 to 74.5 (no gain over 2+10); 3+1 68 to 74; 3+2 72 to 76; 3+4 75 to 77.5; 3+8
76.5 to 78. Saturation at r = 4 to 8 on both lines. One extra block at T = 4 is worth 3 pt or more.

## Results
All 7 runs finished 2026-11-20 with exit code 0 (GPUs 0 and 1, about 55 s per epoch, batch 128, no gradient
accumulation). All numbers are CIFAR-100 test top-1 (10,000 images, 224 px), seed 0, 30 epochs, T11-d recipe. New runs
come from `results/unroll_T39-a.json` to `unroll_T39-g.json`; the 4 reused layouts come from their own task JSONs
(T36-a, T36-b, T11-d, T18 n = 4). `tasks/T39_p_vs_t_sweep/plot.py` reads all 11 JSONs and prints every number below.

| Layout | P (blocks) | Params | T (passes) | GFLOPs / image | Top-1 epoch 30 | Best (epoch) | Source |
|---|---|---|---|---|---|---|---|
| 2+1 | 3W | 1,539,940 | 3 | 0.67 | 66.65 | 66.65 (30) | T36-a |
| 2+2 | 3W | 1,539,940 | 4 | 0.87 | 72.35 | 72.35 (30) | T39-a |
| 2+4 | 3W | 1,539,940 | 6 | 1.28 | 73.77 | 73.86 (29) | T36-b |
| 2+8 | 3W | 1,539,940 | 10 | 2.10 | 73.98 | 74.04 (28) | T39-b |
| 2+10 | 3W | 1,539,940 | 12 | 2.51 | 74.11 | 74.13 (29) | T11-d |
| 2+16 | 3W | 1,539,940 | 18 | 3.73 | 72.69 | 72.73 (29) | T39-c |
| 3+1 | 4W | 1,984,804 | 4 | 0.87 | 74.27 | 74.30 (29) | T39-d |
| 3+2 | 4W | 1,984,804 | 5 | 1.08 | 76.89 | 76.97 (29) | T39-e |
| 3+4 | 4W | 1,984,804 | 7 | 1.49 | 77.99 | 78.04 (29) | T39-f |
| 3+8 | 4W | 1,984,804 | 11 | 2.30 | 77.83 | 77.83 (30) | T39-g |
| 3+9 | 4W | 1,984,804 | 12 | 2.51 | 77.45 | 77.60 (28) | T18 n = 4 |

GFLOPs are forward FLOPs for one 224-px image from `src/metrics.py:count_gflops` (torch `FlopCounterMode`), logged
inside each training run on CUDA on this server, the same counter and device as T36 and T37. Best epoch = the epoch
with the highest test top-1 in the 30-epoch history; the decision lines below use epoch 30, as the rules say.

![accuracy vs block passes](results/acc_vs_T.png)

**How to read this.** x = block passes per image (T), y = test top-1 at epoch 30; each dot is one layout (labelled
h+r), blue = 3 distinct blocks (3W), red = 4 distinct blocks (4W), black dashed = the 12-block ViT-Tiny (85.08, T37),
grey dashed = the target (80.08). Both lines climb steeply up to about 4 loops and then go flat (blue even drops at
2+16); the red line sits 2 to 4 pt above blue everywhere, and neither reaches the target.

### Decision lines (rules fixed in advance, top-1 at epoch 30)
- **"Looping buys 7.5 pt at 3W"**: X = top-1(2+10) - top-1(2+1) = 74.11 - 66.65 = 7.46.
- **"Looping buys 3.2 pt at 4W"**: 3+9 - 3+1 = 77.45 - 74.27 = 3.18.
- **"Saturation loop count" 3W: r = 4.** Best is 2+10 (74.11); the smallest r within 0.8 pt of it is 2+4 (73.77).
- **"Saturation loop count" 4W: r = 4.** Best is 3+4 (77.99); the smallest r within 0.8 pt of it is 3+4 itself
  (3+2 is 76.89, 1.10 below).
- **"Exchange rate at T = 4": 1.9 pt.** top-1(3+1) - top-1(2+2) = 74.27 - 72.35 = 1.92 (same time, one more block).
  Also 3+8 vs 2+8: 77.83 - 73.98 = 3.85 pt; note the T values differ by 1 (3+8 has T = 11, 2+8 has T = 10).
- X = 7.46 pt at 3W is not under 2 pt, so the "Looping adds little at a fixed parameter budget on this model." line
  does not apply.

### How big is this (honest sizing)
One seed per layout; seed spread is 0.3 to 0.8 pt (T15), so a difference under 0.8 pt is not an effect.
- Looping at 3W (7.5 pt) and at 4W (3.2 pt): **big**, 4 to 9 times the seed spread.
- Saturation at r = 4: **too early to tell where exactly inside 4 to 10.** On both lines everything from r = 4 up sits
  within 0.8 pt of the best (3W: 73.77 to 74.11; 4W: 77.45 to 77.99), so those layouts are a tie at one seed.
- 2+16 vs 2+10 (-1.42 pt): **modest**, just under 2x the top of the seed band. Training 16 loops seems to hurt a little;
  it needs seeds before we call it a drop.
- Exchange rate at T = 4 (1.92 pt): **modest**, about 2.4x the seed band. One extra block is worth about 2 pt when only 4
  passes run; with 10 to 11 passes it is worth about 3.9 pt (but T differs by 1 there).
- An extra block beats extra loops at equal FLOPs: 3+1 (0.87 GFLOPs) scores 74.27, level with 2+10 (2.51 GFLOPs, 74.11)
  at about a third of the FLOPs (0.16 pt apart, no effect at one seed). The best looped layout, 3+4 at 77.99, is still
  2.09 pt short of the 80.08 target.

## Prediction check
- 2+2 64 to 69: **wrong** (72.35, 3.4 pt above the range).
- 2+8 73 to 74.5: **right** (73.98).
- 2+16 73 to 74.5 (no gain over 2+10): **wrong on the range** (72.69, 0.3 pt below it); the "no gain over 2+10" part was
  right (72.69 vs 74.11).
- 3+1 68 to 74: **wrong** (74.27, 0.27 pt above the range).
- 3+2 72 to 76: **wrong** (76.89, 0.89 pt above).
- 3+4 75 to 77.5: **wrong** (77.99, 0.49 pt above).
- 3+8 76.5 to 78: **right** (77.83).
- Saturation at r = 4 to 8 on both lines: **right** (r = 4 on both).
- One extra block at T = 4 is worth 3 pt or more: **wrong** (1.92 pt).
Score: 3 of 9 right. The misses are almost all on the low side: short loops (2+2, 3+1, 3+2) did better than expected.
