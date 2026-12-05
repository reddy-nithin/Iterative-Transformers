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
Run 2026-12-04 (Session 3 queue, GPUs 2 and 0, both EXIT 0). CIFAR-100 test top-1, 10k images, seed 0, 30 epochs,
T11-d recipe; one seed per arm. Analysis: `analyse_loop_room.py --arm a|b` on GPU 3.

| Run | Change | Params | Final top-1 raw | EMA | Change vs T11-d mean 73.79 | Size |
|---|---|---|---|---|---|---|
| T11-d (reference) | none | 1,539,940 | 73.79 (3 seeds; seed 0 = 74.11) | n/a | 0 | n/a |
| T45-a | per-loop scales | 1,549,764 (+9,824) | 73.38 | 73.36 | -0.41 | no effect |
| T45-b | 4 register tokens | 1,540,708 (+768) | 73.36 | 73.39 | -0.43 | no effect |

Top-1 at each loop t = 1..10 (test, raw weights):
- T45-a: 1.92, 3.51, 7.33, 19.42, 37.38, 55.62, 67.01, 71.73, 73.29, **73.38**
- T45-b: 2.17, 3.97, 8.39, 25.62, 47.18, 61.56, 69.27, 72.66, **73.62**, 73.36

### T45-a: the learned per-loop scales
![scales](results/scales_T45-a.png)

**How to read this.** *Axes:* x = loop t (which application of the looped block); y = the learned scale, averaged
over the 192 channels (1 = no change from plain T11-d). *Marks:* one line per scale: s_attn multiplies the attention
output, s_mlp the MLP output, s_out the block's whole update. *What to look for:* scales that differ a lot between
loops would mean the loops want to act differently. *Takeaway:* the scales stay within 0.94 to 1.11 and change slowly
and smoothly with t (s_attn flat at 1.11, s_mlp 1.04 to 1.01, s_out 0.94 to 0.98): the loops barely use the freedom
to behave differently, as predicted.

### T45-b: does the CLS token use the registers?
![register attention](results/register_attention_T45-b.png)

**How to read this.** *Axes:* x = loop t; y = the share of the CLS token's attention (0 to 1) that goes to the 4
register tokens, averaged over heads and test images. *Marks:* one dot per loop. *What to look for:* an equal share
over the 201 tokens (1 CLS + 196 patches + 4 registers) would be 4/201 = 0.020. *Takeaway:* the CLS gives the
registers 0.0015 to 0.004, about 5 to 13 times less than an equal share, rising slowly in later loops: it hardly
reads them.

![token norms](results/token_norms_T45-b.png)

**How to read this.** *Axes:* x = loop t; y = mean length (L2 norm) of a token's vector after that loop. *Marks:*
blue = the 4 registers, orange = the 196 patch tokens. *What to look for:* in large ViTs, registers soak up
"high-norm" junk that would otherwise sit on patch tokens; that would show as registers much longer than patches.
*Takeaway:* registers are longer (18 to 27 vs 12 to 21) but both grow at the same steady rate with each loop, so the
registers look like ordinary tokens that grow with the stream, not a separate memory.

**Does the loop gain more from knowing its loop number or from scratch memory? Neither.**
- Both arms land 0.4 pt below T11-d's 3-seed mean, inside the 0.8 pt seed spread: **no effect** for both. Both
  predictions ("within 0.8 pt of T11-d", "scales differ only mildly", "the CLS pays the registers little attention")
  were right.
- The "no space to change" argument (the loop fails because every loop must do the same thing with no room for its
  own state) gets **no support** from these two cheap fixes.
- Side note: with the extras, the early loops are a little more readable than in T42-a (loop 4: 19 to 26%), but the
  model still only reads out a real answer in the last 3 loops.

**Done when:** results table, one line "Does the loop gain more from knowing its loop number or from scratch memory?",
both MLflow runs, and a `task-done` entry.
