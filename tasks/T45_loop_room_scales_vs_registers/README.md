# T45 · Does the loop need to know which loop it is on, or room to store things?

From: voice session 2026-11-20 (wave 3)
Notion: https://notion.so/41e38c73470581689ab7cc43ea76e140

> **In plain words:** Nithin's argument is that the loop has "no space to make each loop different". Test it two ways,
> one change each: (a) tell the block which loop it is on, through small per-loop volume knobs; (b) give it 4 blank
> "scratch" tokens it can write notes into and carry from loop to loop.

- **T45-a, loop-number scales** (H7, Raptor depth scaling): a tiny MLP (1 → 16 → 3·192, GELU, input t / 10) turns the
  loop number t into three scale vectors s_attn, s_mlp, s_out. Last layer starts at zero, so every scale starts at
  exactly 1 and the model starts as T11-d. Block (timm pre-norm form): h = x + s_attn ⊙ attn(norm1(x));
  out = s_out ⊙ (h + s_mlp ⊙ mlp(norm2(h))). 9,824 new parameters. Flag `--loop-scales`.
- **T45-b, registers** (DINOv2): 4 learned tokens (init N(0, 0.02)) appended after the patch tokens once the position
  embedding is added (registers get none); they pass through B0, B1 and every loop and are dropped before the head.
  768 new parameters. Flag `--registers N`.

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

## Runs
| Run | Card | Change | Checkpoint |
|---|---|---|---|
| T45-a | `loop_extras=scales` | per-loop scales from t | `T45-a_loop_scales_30ep.pt` |
| T45-b | `loop_extras=registers` | 4 register tokens | `T45-b_registers4_30ep.pt` |

Code: `src/loop_extras.py` (`LoopScaledBlock`, `RegisterAppend`). Tests:
`PYTHONPATH=. .venv/bin/python -m pytest tasks/T45_loop_room_scales_vs_registers -q` (scales at 1 and 0 registers give
T11-d's output bit for bit; parameter counts; registers present in every loop and dropped by the head).

## Launch
```
CUDA_VISIBLE_DEVICES=2 .venv/bin/python -m src.train_h model=2p10 recipe=t11d loss=final_only ema=decay0p999 \
  loop_extras=scales \
  out_dir=tasks/T45_loop_room_scales_vs_registers/results tag=_T45-a-s0 \
  save_checkpoint=/storage/INSLAB/Data/nrs3qy/itertf-runs/checkpoints/T45-a_loop_scales_30ep.pt \
  mlflow.enabled=true mlflow.run_name=T45-a-s0 \
  mlflow.tags.task=T45 mlflow.tags.wave=4 mlflow.tags.purpose=hypothesis mlflow.tags.arm=a

CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m src.train_h model=2p10 recipe=t11d loss=final_only ema=decay0p999 \
  loop_extras=registers \
  out_dir=tasks/T45_loop_room_scales_vs_registers/results tag=_T45-b-s0 \
  save_checkpoint=/storage/INSLAB/Data/nrs3qy/itertf-runs/checkpoints/T45-b_registers4_30ep.pt \
  mlflow.enabled=true mlflow.run_name=T45-b-s0 \
  mlflow.tags.task=T45 mlflow.tags.wave=4 mlflow.tags.purpose=hypothesis mlflow.tags.arm=b
```

## After training (`analyse_loop_room.py`, to be written while the runs train)
Top-1 raw and EMA vs 73.79; per-loop readout; (a) learned scales per loop; (b) CLS attention on the 4 registers per
loop and the token-norm plot; values appended to the MLflow runs, plots with "How to read this" captions here.

## Predictions (written before running, low confidence; copied verbatim from the spec)
- T45-a, loop-number scales: within 0.8 pt of T11-d (no effect). Per-loop LoRA, which had more freedom, also gave
  nothing. The learned scales differ only mildly across loops.
- T45-b, registers: within 0.8 pt of T11-d (no effect). The CLS pays them little attention.
- If either clears the bar, the "no space to change" argument gets its first support.

**Recipe check:** [ ] yes / [x] no (decided 2026-12-04: hypothesis tasks are logged, not tuned)

## Results
Not run yet (code, cards and smoke tests: Session 3 build, 2026-12-04; real launches wait for Nithin's OK).

**Done when:** results table, one line "Does the loop gain more from knowing its loop number or from scratch memory?",
both MLflow runs, and a `task-done` entry.
