# T43 · Dr. Uddin's gate idea: can a learned gate on the CLS update tell the loop when to stop?

From: Dr. Uddin, Teams 2026-11-20 (halting ideas)
Notion: row pending (ledger tag "learned stop gate")

> **In plain words:** add a tiny dial, alpha (0 to 1), that decides how much of each loop's change CLS takes. If the
> dial goes near 0 for an image, that image has stopped collecting new evidence and the loop could stop for it. Three
> ways to wire the dial, three training runs. "Halting" = stopping the loop early, separately for each image.

His formula: CLS = (1 - alpha) · CLS + alpha · MLP(CLS); alpha is an "evidence collection factor". Settled with him:
the update uses CLS only, not the patches.

**Inside one loop** (x = CLS entering the loop; patch tokens always get the normal update): a = attention change, so
h = x + a; m = MLP change computed from h (normal block output x + a + m); alpha = sigmoid(w · layernorm(x) + b) with a
parameter-free layernorm (raw CLS length grows every loop, T27). One alpha per image per loop; w (192 numbers) and b
(1 number) shared across loops = 193 new parameters. Start: w = 0, b = +3 (alpha about 0.95) for all three. No extra
loss on alpha; training stays 10 fixed loops with final-only loss.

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
| Run | Card | New CLS | Alpha near 0 means | Checkpoint |
|---|---|---|---|---|
| T43-a | `gate=literal` | (1 - alpha) · h + alpha · m (his formula as written) | keep h; CLS still moved through attention | `T43-a_gate_literal_30ep.pt` |
| T43-b | `gate=whole` | x + alpha · (a + m) | CLS frozen, a clean stop signal | `T43-b_gate_whole_30ep.pt` |
| T43-c | `gate=mlp_only` | x + a + alpha · m | CLS still moves through attention | `T43-c_gate_mlp_only_30ep.pt` |

Code: `src/cls_gate.py` (`GatedCLSBlock`), flags `--cls-gate {none,literal,whole,mlp_only}` and `--cls-gate-bias`
(default 3.0), both stored in the checkpoint's `model_kwargs`. Per-epoch numbers `alpha_mean_l01` .. `alpha_mean_l10`
(mean alpha at each loop over the epoch's training batches) go to the results JSON and MLflow. Note: w and b are
ordinary parameters, so AdamW's weight decay (0.05) also pulls b slowly toward 0 (about 3 to 2.6 over 30 epochs if
no gradient pushed back); kept, because the recipe applies decay to all parameters.

Tests: `PYTHONPATH=. .venv/bin/python -m pytest tasks/T43_cls_gate -q` (gate off = T11-d bit for bit; alpha = 1:
whole and mlp_only = normal block; alpha = 0: whole leaves CLS unchanged, literal gives h; patch tokens identical across
variants; w and b get gradient; 193 parameters) and `tests/test_cards.py` (cards = flags, launch commands compose).

Held-out images for the exit threshold: `heldout_train_idx.json` = 5,000 CIFAR-100 TRAIN indices,
`numpy.random.default_rng(0).permutation(50000)[:5000]` (reused by T42). They were seen in training (all runs train on
the full 50k, as T11-d did), so thresholds picked on them are labelled "optimistic, too early to tell".

## Launch (one tmux window per GPU)
```
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m src.train_h model=2p10 recipe=t11d loss=final_only ema=decay0p999 \
  gate=literal \
  out_dir=tasks/T43_cls_gate/results tag=_T43-a-s0 \
  save_checkpoint=/storage/INSLAB/Data/nrs3qy/itertf-runs/checkpoints/T43-a_gate_literal_30ep.pt \
  mlflow.enabled=true mlflow.run_name=T43-a-s0 \
  mlflow.tags.task=T43 mlflow.tags.wave=4 mlflow.tags.purpose=hypothesis mlflow.tags.arm=a

CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m src.train_h model=2p10 recipe=t11d loss=final_only ema=decay0p999 \
  gate=whole \
  out_dir=tasks/T43_cls_gate/results tag=_T43-b-s0 \
  save_checkpoint=/storage/INSLAB/Data/nrs3qy/itertf-runs/checkpoints/T43-b_gate_whole_30ep.pt \
  mlflow.enabled=true mlflow.run_name=T43-b-s0 \
  mlflow.tags.task=T43 mlflow.tags.wave=4 mlflow.tags.purpose=hypothesis mlflow.tags.arm=b

CUDA_VISIBLE_DEVICES=2 .venv/bin/python -m src.train_h model=2p10 recipe=t11d loss=final_only ema=decay0p999 \
  gate=mlp_only \
  out_dir=tasks/T43_cls_gate/results tag=_T43-c-s0 \
  save_checkpoint=/storage/INSLAB/Data/nrs3qy/itertf-runs/checkpoints/T43-c_gate_mlp_only_30ep.pt \
  mlflow.enabled=true mlflow.run_name=T43-c-s0 \
  mlflow.tags.task=T43 mlflow.tags.wave=4 mlflow.tags.purpose=hypothesis mlflow.tags.arm=c
```

## After training (`analyse_gate.py`, to be written while the runs train)
Final top-1 raw and EMA vs T11-d; alpha at loops 1..10 on the test set (mean, std, 10th and 90th percentiles, plot);
AUROC of -alpha_t for "the loop-t answer is already right" per loop and pooled over t = 2..10, next to max-softmax
confidence (T35: 0.85); exit curve and scoreboard plot as in the spec; per-loop values appended to the training run
in MLflow. If alpha is flat (all near 0 or all near 1 at every loop) the gate learned nothing: say so, don't tune
around it.

## Predictions (written before running, low confidence; copied verbatim from the spec)
- T43-a (literal): loses 2 or more points against T11-d. Alpha may drift toward 0 for every image (a "stop
  everywhere" gate).
- T43-b (whole): within 0.8 pt of T11-d. Alpha stays near 1 (nothing in training rewards it for dropping), so it
  makes a weak stop signal.
- T43-c (MLP only): like T43-b, with an even weaker stop signal.

**Recipe check:** [ ] yes / [x] no (decided 2026-12-04: hypothesis tasks are logged, not tuned)

## Results
Not run yet (code, cards and smoke tests: Session 3 build, 2026-12-04; real launches wait for Nithin's OK).

**Done when:** results table (3 rows + T11-d, raw and EMA top-1), the alpha plots, the scoreboard plots, one line
"Does a learned gate on the CLS update give a stop signal that beats fixed depth?", the three MLflow runs with the
appended analysis, and a `task-done` entry.
