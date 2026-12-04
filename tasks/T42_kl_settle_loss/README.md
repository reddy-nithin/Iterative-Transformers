# T42 · Dr. Uddin's KL idea: does training the loop's predictions to settle make "stop when they settle" work?

From: Dr. Uddin, Teams 2026-11-20 (halting ideas)
Notion: row pending (ledger tag "settle loss")

> **In plain words:** teach the model, during training, that each loop's guess should already look like the next
> loop's guess. Then at test time stop an image once its guess stops changing. Stopping on "the guess stopped
> changing" alone was weak three times before; the training term is the new part.

p_t = class probabilities read at loop t (softmax of the loop-t readout). **KL** (Kullback-Leibler divergence) measures
how much one probability distribution differs from another; 0 means identical. Test-time "exit when KL is small" alone
was weak three times (T8, T31, T35: AUROC 0.64).

**Loss** = final-loop cross-entropy (as T11-d) + lambda · mean over t = 2..10 of KL(stopgrad(p_t) || p_(t-1)).
"stopgrad" = the earlier loop is pulled toward the later one, never the reverse (loop 10 is the most accurate).
Temperature 1, float32 under AMP. lambda = 0.1 (T42-a) and 1.0 (T42-b).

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
| Run | Card | lambda | Checkpoint |
|---|---|---|---|
| T42-a | `halting=kl_settle_0p1` | 0.1 | `T42-a_kl_settle_0.1_30ep.pt` |
| T42-b | `halting=kl_settle_1p0` | 1.0 | `T42-b_kl_settle_1.0_30ep.pt` |

Code: `src/kl_settle.py`, flag `--kl-settle-weight` (default 0.0 = off, per-loop logits not computed). Per-epoch numbers
`train_ce_final` (final CE, unweighted) and `train_kl_settle` (the KL term, unweighted).

Tests: `PYTHONPATH=. .venv/bin/python -m pytest tasks/T42_kl_settle_loss -q` (weight 0 = T11-d outputs and loss bit
for bit; no gradient into the later loop's logits; identical loops give 0; a 2-image, 3-class toy matches the
hand-computed value).

## Launch
```
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m src.train_h model=2p10 recipe=t11d loss=final_only ema=decay0p999 \
  halting=kl_settle_0p1 \
  out_dir=tasks/T42_kl_settle_loss/results tag=_T42-a-s0 \
  save_checkpoint=/storage/INSLAB/Data/nrs3qy/itertf-runs/checkpoints/T42-a_kl_settle_0.1_30ep.pt \
  mlflow.enabled=true mlflow.run_name=T42-a-s0 \
  mlflow.tags.task=T42 mlflow.tags.wave=4 mlflow.tags.purpose=hypothesis mlflow.tags.arm=a

CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m src.train_h model=2p10 recipe=t11d loss=final_only ema=decay0p999 \
  halting=kl_settle_1p0 \
  out_dir=tasks/T42_kl_settle_loss/results tag=_T42-b-s0 \
  save_checkpoint=/storage/INSLAB/Data/nrs3qy/itertf-runs/checkpoints/T42-b_kl_settle_1.0_30ep.pt \
  mlflow.enabled=true mlflow.run_name=T42-b-s0 \
  mlflow.tags.task=T42 mlflow.tags.wave=4 mlflow.tags.purpose=hypothesis mlflow.tags.arm=b
```

## After training (`analyse_kl.py`, to be written while the runs train)
Final top-1 raw and EMA; mean KL per loop t = 2..10 on the test set; AUROC of -KL_t for "loop-t answer is already
right", per loop and pooled, next to max confidence; exit curve (stop at the first t >= 2 with KL_t < epsilon;
epsilon chosen on the T43 held-out train images) and the scoreboard plot as for T43; values appended to the MLflow run.

## Predictions (written before running, low confidence; copied verbatim from the spec)
- T42: top-1 within 0.8 pt of T11-d. KL's AUROC rises above 0.64 but stays below confidence's 0.85.

**Recipe check:** [ ] yes / [x] no (decided 2026-12-04: hypothesis tasks are logged, not tuned)

## Results
Not run yet (code, cards and smoke tests: Session 3 build, 2026-12-04; real launches wait for Nithin's OK).

**Done when:** results table (2 rows + T11-d), the scoreboard plots, one line "Does training with a KL term make KL a
useful stop signal?", both MLflow runs with the appended analysis, and a `task-done` entry.
