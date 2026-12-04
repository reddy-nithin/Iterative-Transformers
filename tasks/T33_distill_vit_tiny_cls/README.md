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
Not run yet (code, cards and smoke tests: Session 3 build, 2026-12-04; real launches wait for Nithin's OK).

**Done when:** results table (7 arms + T11-d), the per-loop cosine plot with its caption, one line "Which way of
copying the full ViT helps most, and does it close part of the 73.79 vs 85.08 gap?", seven MLflow runs, and a
`task-done` entry.
