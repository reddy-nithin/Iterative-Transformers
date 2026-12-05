# T33 · Distillation: which way of copying the full ViT helps the looped model most?

From: voice session 2026-11-20 (wave 3) (v2 of the task first raised in the meeting of 2026-11-10)
Notion: https://notion.so/41438c73470581ce9e1ec1664f201f38

> **In plain words:** "distillation" = the student (our looped model) learns from a teacher (the full 12-block model)
> as well as from the labels. Seven ways of copying, one run each: copy only the final summary, copy only the final
> answers, or copy the teacher's whole path layer by layer, with different ways of fading the help out.

- **Teacher:** T37's fine-tuned 12-block ViT-Tiny (85.08), `/storage/INSLAB/Data/nrs3qy/checkpoints/itertf/T37-a_baseline_12blk_30ep.pt`; frozen, eval mode, no gradient, sees the same
  augmented batch. Its test top-1 is checked before training (a full-data run stops if it is not 85.08 within 0.05)
  and stored as `teacher_test_acc` in the results JSON and in every epoch's record.
- **Path ladder:** student state after loop k (k = 1..10) ↔ teacher output of layer k + 2 (1-based; timm block k + 1).
- **Path loss** per loop, after a parameter-free layernorm on both sides: L_k = 2 · MSE(CLS) + MSE(patch tokens)
  (decided 2026-12-04), averaged over loops; beta = 1.
- **Teacher forcing (TF):** at loop k, the teacher's layer k + 1 output goes through the student's looped block and is
  compared with the teacher's layer k + 2 output. Copy = lambda · TF + (1 - lambda) · self-fed; lambda fades 0.5 → 0
  (Raptor) over optimizer steps. The CE forward pass is always self-fed.

## Recipe and rules (same for every run here)
T11-d recipe: layout 2+10 (pretrained ViT-Tiny blocks B0, B1 kept distinct, then pretrained block B2 applied 10 times,
no tail; readout = classifier(final_norm(x)[:, 0]), token 0 = CLS), 30 epochs, AdamW lr 5e-4 all parameters, weight
decay 0.05, 1 warmup epoch then cosine, batch 128, seed 0, AMP, label smoothing 0.1, final-loop cross-entropy only,
nothing frozen. Cards `model=2p10 recipe=t11d loss=final_only` (Session 2's test proves they equal the logged T11-d
command). Every run adds `ema=decay0p999`: an EMA (exponential moving average: a slow running average of the weights,
ema = 0.999 · ema + 0.001 · weights after every step) that is **evaluation only**, so the raw-weights run is
unchanged (tested). Each run changes exactly one card group on top of that.

Reference numbers (CIFAR-100 test top-1, T11-d recipe, 30 epochs): T11-d 73.79 (3-seed mean, spread 0.77), seed 0 =
74.11; 12-block ViT-Tiny (T37) 85.08. Seed spread is 0.3 to 0.8 pt (T15), so **a one-seed difference under 0.8 pt is
not an effect**; bar for a win: more than 0.8 pt above 73.79.

Launch through `src.train_h` only (one tmux session per run, one GPU each, `nvidia-smi` first). Before each real
launch, run the same command with `--cfg job` appended (Hydra prints the final settings and exits) and paste it into
the tmux log. Results JSON: `results/unroll_<run>.json`; MLflow experiment `itertf-tasks`, run name `<run>`.
Checkpoints: `/storage/INSLAB/Data/nrs3qy/itertf-runs/checkpoints/`.

## Runs (each = CE + one copying loss)
| Run | Card | Copying loss | Fade | Checkpoint |
|---|---|---|---|---|
| T33-a | `distill=final_cls` | 1 - cos(student final CLS, teacher final CLS), each after its own final norm | none | `T33-a_final_cls_30ep.pt` |
| T33-b | `distill=final_logits` | tau² · KL(teacher soft ‖ student soft), tau = 4 | none | `T33-b_final_logits_30ep.pt` |
| T33-c | `distill=path_tf_quarter` | path loss to the end of training | TF fades over the first 25% | `T33-c_path_tf_quarter_30ep.pt` |
| T33-d | `distill=path_tf_half` | as c | TF fades over the first 50% | `T33-d_path_tf_half_30ep.pt` |
| T33-e | `distill=path_off_quarter` | self-fed path loss only | path loss fades 1 → 0 by 25%, then CE only | `T33-e_path_off_quarter_30ep.pt` |
| T33-f | `distill=path_off_half` | as e | path loss fades out by 50% | `T33-f_path_off_half_30ep.pt` |
| T33-g | `distill=path_full_readout` | as c, plus CE at every loop with **equal** weights (not T13's 0.85^(10 - t)) | TF over the first 25% | `T33-g_path_full_readout_30ep.pt` |

Code: `src/distill.py` (`Distiller`), flags `--distill`, `--teacher-checkpoint` (required when on), `--distill-weight`
1.0, `--distill-tau` 4.0, `--path-cls-weight` 2.0, `--path-beta` 1.0. Per-epoch numbers: `train_ce`,
`train_distill_loss` (unweighted; for e/f only while the path loss is still on), `tf_lambda` (c, d, g), `path_weight`
(e, f), `teacher_test_acc`. Once e/f's path weight reaches 0 the teacher pass is skipped (CE only).

Tests: `PYTHONPATH=. .venv/bin/python -m pytest tasks/T33_distill_vit_tiny_cls -q` (teacher gets no gradient and is
unchanged; ladder indices; fade values; equal-weight CE for g; the checkpoint holds no teacher keys; 2 epochs of every
arm on 8 images).

## Launch (GPU 0: a, then d, then g; GPU 1: b, then e; GPU 2: c, then f; each GPU's runs chained with `&&` in its own tmux session)
```
# T33-a, GPU 0 (1st)
.venv/bin/python -m src.train_h model=2p10 recipe=t11d loss=final_only ema=decay0p999 \
  distill=final_cls \
  out_dir=tasks/T33_distill_vit_tiny_cls/results tag=_T33-a-s0 \
  save_checkpoint=/storage/INSLAB/Data/nrs3qy/itertf-runs/checkpoints/T33-a_final_cls_30ep.pt \
  mlflow.enabled=true mlflow.run_name=T33-a-s0 \
  mlflow.tags.task=T33 mlflow.tags.wave=4 mlflow.tags.purpose=hypothesis mlflow.tags.arm=a

# T33-b, GPU 1 (1st)
.venv/bin/python -m src.train_h model=2p10 recipe=t11d loss=final_only ema=decay0p999 \
  distill=final_logits \
  out_dir=tasks/T33_distill_vit_tiny_cls/results tag=_T33-b-s0 \
  save_checkpoint=/storage/INSLAB/Data/nrs3qy/itertf-runs/checkpoints/T33-b_final_logits_30ep.pt \
  mlflow.enabled=true mlflow.run_name=T33-b-s0 \
  mlflow.tags.task=T33 mlflow.tags.wave=4 mlflow.tags.purpose=hypothesis mlflow.tags.arm=b

# T33-c, GPU 2 (1st)
.venv/bin/python -m src.train_h model=2p10 recipe=t11d loss=final_only ema=decay0p999 \
  distill=path_tf_quarter \
  out_dir=tasks/T33_distill_vit_tiny_cls/results tag=_T33-c-s0 \
  save_checkpoint=/storage/INSLAB/Data/nrs3qy/itertf-runs/checkpoints/T33-c_path_tf_quarter_30ep.pt \
  mlflow.enabled=true mlflow.run_name=T33-c-s0 \
  mlflow.tags.task=T33 mlflow.tags.wave=4 mlflow.tags.purpose=hypothesis mlflow.tags.arm=c

# T33-d, GPU 0 (2nd)
.venv/bin/python -m src.train_h model=2p10 recipe=t11d loss=final_only ema=decay0p999 \
  distill=path_tf_half \
  out_dir=tasks/T33_distill_vit_tiny_cls/results tag=_T33-d-s0 \
  save_checkpoint=/storage/INSLAB/Data/nrs3qy/itertf-runs/checkpoints/T33-d_path_tf_half_30ep.pt \
  mlflow.enabled=true mlflow.run_name=T33-d-s0 \
  mlflow.tags.task=T33 mlflow.tags.wave=4 mlflow.tags.purpose=hypothesis mlflow.tags.arm=d

# T33-e, GPU 1 (2nd)
.venv/bin/python -m src.train_h model=2p10 recipe=t11d loss=final_only ema=decay0p999 \
  distill=path_off_quarter \
  out_dir=tasks/T33_distill_vit_tiny_cls/results tag=_T33-e-s0 \
  save_checkpoint=/storage/INSLAB/Data/nrs3qy/itertf-runs/checkpoints/T33-e_path_off_quarter_30ep.pt \
  mlflow.enabled=true mlflow.run_name=T33-e-s0 \
  mlflow.tags.task=T33 mlflow.tags.wave=4 mlflow.tags.purpose=hypothesis mlflow.tags.arm=e

# T33-f, GPU 2 (2nd)
.venv/bin/python -m src.train_h model=2p10 recipe=t11d loss=final_only ema=decay0p999 \
  distill=path_off_half \
  out_dir=tasks/T33_distill_vit_tiny_cls/results tag=_T33-f-s0 \
  save_checkpoint=/storage/INSLAB/Data/nrs3qy/itertf-runs/checkpoints/T33-f_path_off_half_30ep.pt \
  mlflow.enabled=true mlflow.run_name=T33-f-s0 \
  mlflow.tags.task=T33 mlflow.tags.wave=4 mlflow.tags.purpose=hypothesis mlflow.tags.arm=f

# T33-g, GPU 0 (3rd)
.venv/bin/python -m src.train_h model=2p10 recipe=t11d loss=final_only ema=decay0p999 \
  distill=path_full_readout \
  out_dir=tasks/T33_distill_vit_tiny_cls/results tag=_T33-g-s0 \
  save_checkpoint=/storage/INSLAB/Data/nrs3qy/itertf-runs/checkpoints/T33-g_path_full_readout_30ep.pt \
  mlflow.enabled=true mlflow.run_name=T33-g-s0 \
  mlflow.tags.task=T33 mlflow.tags.wave=4 mlflow.tags.purpose=hypothesis mlflow.tags.arm=g
```

## After training (`analyse_distill.py`, to be written while the runs train)
Top-1 raw and EMA vs 73.79; per-loop readout; per-loop cosine between student CLS (loop k) and teacher CLS (layer
k + 2), plot `results/cls_cos_per_loop.png` with a "How to read this" caption; wall time per epoch; values appended
to the MLflow runs. Expected cost +30 to 50% per epoch (teacher pass).

## Predictions (written before running, low confidence; copied verbatim from the spec)
"pt" = top-1 points vs T11-d (73.79). The bar is +0.8 pt.
- T33-a, final CLS: within 0.8 pt of T11-d (no effect). One vector at the end is a weak signal.
- T33-b, final answers: +0.5 to +2 pt. The final-only arm most likely to clear the bar.
- T33-c and T33-d, path copy with the teacher-forcing fade: the best arms, +1 to +3 pt. c and d land within 0.8 pt
  of each other, so the fade length stays open.
- T33-e and T33-f, path copy as a warm-up only: smaller gains than c and d, 0 to +1.5 pt. The benefit fades after
  copying stops; f (copying until halfway) is at least as good as e.
- T33-g, path copy plus a per-loop grade: final top-1 within 0.8 pt of c, but higher accuracy at loop 4 than c.
  That makes it the best base for halting later.
- In c, d and g the per-loop cosine with the teacher rises across loops and ends above 0.8 at loop 10.
- No arm reaches 80. The 85.08 gap is partly capacity.
- EMA: +0.2 to +0.5 pt over the raw weights in every arm.

Open by decision: if c and d (or e and f) land within 0.8 pt, the fade length stays open; next step seeds 1 and 2.

**Recipe check:** [ ] yes / [x] no (decided 2026-12-04: hypothesis tasks are logged, not tuned)

## Results
Run 2026-12-04 (Session 3 queue, GPUs 0-2, all 7 EXIT 0). CIFAR-100 test top-1, 10k images, seed 0, 30 epochs,
T11-d recipe; **one seed per arm**. Teacher check passed in every run (85.08). Analysis: `analyse_distill.py --arm <x>`
on GPU 3. Epoch times were measured while 2 to 3 other trainings shared the box, so read them only relative to each
other (a and b, with no path loss, took about 60 s).

| Run | Copies | Final top-1 raw | EMA | vs T11-d 73.79 | Top-1 at loop 4 | CLS cosine at loop 5 / 10 | s/epoch | Size |
|---|---|---|---|---|---|---|---|---|
| T11-d (reference) | nothing | 73.79 (3 seeds; seed 0 = 74.11) | n/a | 0 | n/a | n/a | n/a | n/a |
| T33-a | final CLS | 73.56 | 73.47 | -0.23 | 19.61 | 0.58 / 0.64 | 60.8 | no effect |
| T33-b | final answers (soft labels) | 73.96 | 73.95 | +0.17 | 30.06 | 0.51 / 0.40 | 60.1 | no effect |
| T33-c | path, TF fades over 25% | 75.50 | 75.51 | +1.71 | 5.82 | 0.93 / 0.71 | 72.5 | modest |
| T33-d | path, TF fades over 50% | **75.67** | 75.66 | **+1.88** | 5.08 | 0.93 / 0.71 | 73.5 | modest |
| T33-e | path, off after 25% | 75.17 | 75.23 | +1.38 | 7.17 | 0.80 / 0.49 | 67.8 | modest |
| T33-f | path, off after 50% | 75.30 | 75.42 | +1.51 | 6.38 | 0.87 / 0.58 | 63.3 | modest |
| T33-g | path + CE at every loop | 74.04 | 73.97 | +0.25 | **73.61** | 0.91 / 0.74 | 68.8 | no effect (final); big (early loops) |
| T37 teacher, 12 blocks | (teacher) | 85.08 | | +11.29 | | | | |

Top-1 at each loop t = 1..10 (test, raw weights):
- T33-a: 2.34, 2.46, 5.11, 19.61, 44.36, 60.48, 68.56, 72.06, 73.48, 73.56
- T33-b: 1.37, 4.07, 10.69, 30.06, 54.21, 66.05, 70.92, 72.98, 73.77, 73.96
- T33-c: 1.53, 2.08, 3.06, 5.82, 14.15, 30.80, 51.19, 64.64, 72.58, 75.50
- T33-d: 1.76, 2.26, 2.98, 5.08, 11.02, 29.24, 51.04, 64.83, 72.70, 75.67
- T33-e: 0.99, 1.31, 2.46, 7.17, 24.42, 50.66, 65.92, 72.62, 74.88, 75.17
- T33-f: 1.01, 1.42, 2.82, 6.38, 18.56, 43.45, 62.79, 71.64, 74.83, 75.30
- T33-g: 58.58, 68.61, 72.28, 73.61, 74.12, **74.50**, 74.39, 74.29, 74.15, 74.04

Terms used above:
- **Path copy**: after every loop k, the student's tokens are pulled toward the teacher's tokens after layer k + 2
  (mean squared error after a layernorm, CLS weighted 2x).
- **TF (teacher forcing)**: part of the time the looped block is fed the teacher's own layer k + 1 tokens instead of
  its own, so early mistakes do not pile up; the share fades from 0.5 to 0 over the first 25% or 50% of training.
- **CLS cosine**: cosine similarity between the student's CLS vector after loop k and the teacher's CLS after layer
  k + 2; 1 = pointing the same way, 0 = unrelated.

![CLS cosine per loop](results/cls_cos_per_loop.png)

**How to read this.** *Axes:* x = student loop k (compared with teacher layer k + 2); y = cosine similarity between
the student's CLS vector and the teacher's (1 = same direction). *Marks:* one line per arm. *What to look for:*
lines near 1 all the way across mean the loop follows the teacher's layer-by-layer path; a line that drops early
means the loop takes its own route. *Takeaway:* the path arms (c, d, g on top; then f, e) follow the teacher closely
for the first 5 to 6 loops and then drift; c and d are almost the same line; the final-only arms (a, b) leave the
teacher's path from loop 3 on. Every arm dips at loop 9 and partly recovers at loop 10, so no arm stays above 0.8 to
the end.

**Which way of copying the full ViT helps most, and does it close part of the 73.79 vs 85.08 gap?** Copying the
teacher's **path** (every loop vs the matching teacher layer) helps; copying only the end does not.
- Path arms c, d, e, f: +1.4 to +1.9 pt over T11-d, one seed each. Each is above the 0.8 pt seed-spread bar, and all
  four agree, so this is **modest** and the first consistent gain in a while. It closes about 17% of the 11.3 pt gap
  to the 12-block model (best: d, 1.9 of 11.3), so most of the gap remains.
- Final-only arms a (final CLS) and b (final answers): **no effect** (-0.2 and +0.2).
- Fade length: c vs d (25% vs 50% teacher forcing) differ by 0.17 pt and e vs f by 0.13 pt: **no effect**, so the
  fade length stays open. Keeping the path loss on to the end (c, d) beats switching it off (e, f) by about 0.3 pt,
  which is inside the noise: **too early to tell**.
- T33-g (path copy + equal-weight CE at every loop) trades final accuracy for early readouts: 74.04 at loop 10, but
  73.61 already at loop 4 and 74.50 at loop 6 (c: 5.82 at loop 4). Its curve peaks at loop 6, so a "stop at loop 6"
  model is as good as T11-d's full 10 loops: a **big** change in where the answer becomes readable, which makes g the
  natural base for halting work.
- EMA adds nothing here (-0.09 to +0.12 pt), unlike the +0.2 to +0.5 predicted.

Predictions vs results:
| Prediction | Result |
|---|---|
| a: no effect | right (-0.23) |
| b: +0.5 to +2 pt, the final-only arm most likely to clear the bar | wrong (+0.17) |
| c and d are the best arms, +1 to +3 pt, within 0.8 pt of each other | right (+1.71, +1.88; 0.17 apart) |
| e and f: smaller gains than c and d, 0 to +1.5 pt; f at least as good as e | right (+1.38, +1.51; f > e by 0.13) |
| g: final within 0.8 pt of c, higher accuracy at loop 4 than c | half right: loop 4 far higher (73.61 vs 5.82), but final 1.46 below c |
| c, d, g: CLS cosine rises across loops and ends above 0.8 at loop 10 | wrong: it falls with depth, ends at 0.71 to 0.74 |
| no arm reaches 80 | right (best 75.67) |
| EMA +0.2 to +0.5 pt in every arm | wrong (-0.09 to +0.12) |

**Next step (by the decision above):** seeds 1 and 2 of the best path arm (d, or c since they tie) to confirm the
+1.9 pt, and seed 1 of g. Not launched: waiting for Nithin / Dr. Uddin.

**Done when:** results table (7 arms + T11-d), the per-loop cosine plot with its caption, one line "Which way of
copying the full ViT helps most, and does it close part of the 73.79 vs 85.08 gap?", seven MLflow runs, and a
`task-done` entry.
