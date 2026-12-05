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
Run 2026-12-04 (Session 3 queue, GPUs 0 and 1, both EXIT 0). CIFAR-100 test top-1, 10k images, seed 0, 30 epochs,
T11-d recipe; one seed per arm. Analysis: `analyse_kl.py --arm a|b` on GPU 3; its own re-evaluation matches the logged
final accuracy exactly (0.00 pt difference, both arms).

| Run | lambda | Final top-1 raw | EMA | Change vs T11-d mean 73.79 | KL AUROC (pooled) | Max-confidence AUROC | KL exit: test top-1 at mean loops | Gain over best fixed-depth mix |
|---|---|---|---|---|---|---|---|---|
| T11-d (reference) | 0 | 73.79 (3 seeds; seed 0 = 74.11) | n/a | 0 | 0.64 (T35) | 0.85 | n/a | n/a |
| T42-a | 0.1 | 72.79 | 72.94 | -1.00 | 0.68 | 0.85 | 72.48 at 6.85 loops | +0.11 |
| T42-b | 1.0 | 71.40 | 71.56 | -2.39 | 0.67 | 0.85 | 71.78 at 4.48 loops | +0.65 |

Top-1 at each loop t = 1..10 (test, raw weights):
- T42-a: 15.97, 35.00, 52.80, 62.80, 67.94, 71.22, 72.58, 73.07, **73.15**, 72.79
- T42-b: 49.86, 63.34, 68.61, 70.62, 71.68, 71.95, 72.07, **72.11**, 71.80, 71.40

Mean KL between loop t and t-1 (t = 2..10): T42-a 0.40 falling to 0.008; T42-b 0.50 falling to 0.003. The bigger
lambda makes the early loops much better (loop 1: 49.9 vs 16.0) and the loops settle sooner, but the last loop is worse.

Terms used above:
- **AUROC** (area under the ROC curve): how well a score ranks "this loop's answer is already right" above "already
  wrong". 0.5 = coin flip, 1.0 = perfect. For KL the score is -KL (small change = probably right).
- **KL exit**: stop each image at the first loop t >= 2 whose KL to the previous loop is below a cutoff epsilon.
  Epsilon was chosen on 5k held-out TRAIN images (T43's set), never on test: 0.0199 (a), 0.0210 (b).
- **Best fixed-depth mix**: the best accuracy you could get at the same average number of loops just by sending a
  fixed share of images through k loops and the rest through k+1 (the upper envelope of the per-loop curve). A
  stopping rule is only useful if it beats this line.

Scoreboard plots: `results/scoreboard_T42-a.png`, `results/scoreboard_T42-b.png`.

**How to read this.** *Axes:* x = average loops used per image (compute cost); y = CIFAR-100 test top-1 (%).
*Marks:* orange squares = fixed depth (every image stops at loop k); solid orange line = best mix of fixed depths
(the bar to beat); blue dotted line = the KL exit as the cutoff changes; red star = the cutoff chosen on held-out
train images; green line = the best case possible for this model (oracle: each image stops at the first loop that
is already right, T35's method); grey dashed line = the same oracle for the earlier T31-a model, for comparison.
*What to look for:* a stopping rule helps only where the blue line sits clearly ABOVE the orange line; the gap up to
the green line is what a perfect stop signal would add. *Takeaway:* the blue line sits on or just above the orange
line (largest gap about 1 pt, around 3-4 loops in T42-b), far below the green line, so stopping on KL buys almost
nothing over simply running fewer loops for everyone.

**Does training with a KL term make KL a useful stop signal? No.**
- KL's AUROC rose only from 0.64 to 0.67-0.68: **no effect** worth using (confidence stays at 0.85, far ahead).
- The exit gain over the best fixed-depth mix is +0.11 (a) and +0.65 (b), one seed each: **too early to tell / no
  effect**; both are under the 0.8 pt seed spread.
- The KL term costs accuracy at the final loop: -1.0 pt (a, **modest**, just past the 0.8 pt noise bar) and -2.4 pt
  (b, **modest to big**). Prediction "top-1 within 0.8 pt of T11-d" was wrong for both; "AUROC above 0.64 but below
  0.85" was right, but the rise is tiny.
- Side note: both arms peak one or two loops before the end (a at loop 9, b at loop 8), then dip, as seen in T35.

**Done when:** results table (2 rows + T11-d), the scoreboard plots, one line "Does training with a KL term make KL a
useful stop signal?", both MLflow runs with the appended analysis, and a `task-done` entry.
