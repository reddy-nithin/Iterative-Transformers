# Hydra cards for python -m src.train_h

A card is a YAML file of src.train settings. `train.yaml` picks one card from each folder (`model/`, `recipe/`,
`loss/`) and adds the run keys and the mlflow block. Every group card starts with `# @package _global_`, so its
keys land at the top level: every training key is a src.train flag name with underscores (`--unique-blocks` is
`unique_blocks`), and `python -m src.train --help` documents every key. The card is turned into exactly the
argparse settings the matching src.train command would give, and trained by the same loop. A key that is not a
src.train flag is an error.

With no overrides you get the T11-d run: 2+10, 30 epochs, lr 5e-4.

Session 3 groups (the `none` card of each is current behaviour and is the default; pick at most one non-`none` card
from gate/halting/distill/loop_extras per run):

| Group | Cards | What it changes | Task |
|---|---|---|---|
| `ema/` | none, decay0p999 | EMA of the weights, evaluation only (`--ema-decay`) | all wave-4 runs |
| `gate/` | none, literal, whole, mlp_only | learned gate on the looped CLS update (`--cls-gate`) | T43 |
| `halting/` | none, kl_settle_0p1, kl_settle_1p0 | KL settle term (`--kl-settle-weight`) | T42 |
| `loop_extras/` | none, scales, registers | per-loop scales (`--loop-scales`) or 4 registers (`--registers`) | T45 |
| `distill/` | none + 7 arms | copying the T37 teacher (`--distill` and friends) | T33 |

Card names avoid dots and on/off (`0p1` = 0.1; YAML may read on/off as true/false).

Rules for writing cards: one key lives in one card only; train.yaml never sets a key a group card owns;
`_self_` stays last in the defaults list; floats with a decimal point (5.0e-4); quote "none".

Override on the command line (run from the repo root):

    python -m src.train_h model=3p4                       # pick another model card (model= always picks a card)
    python -m src.train_h epochs=1 subset=512             # change a value
    python -m src.train_h +body_loops=6                   # set a flag no card lists (needs +)
    python -m src.train_h mlflow.enabled=true mlflow.tags.task=T43 mlflow.tags.wave=4 mlflow.tags.purpose=hypothesis
    python -m src.train_h +mlflow.tags.layout=2p10        # an extra tag (needs +)

See the final settings without running:

    python -m src.train_h model=3p4 --cfg job

Each launch gets a folder runs/hydra/<date>/train_h_<time>_<gpu>/ with .hydra/config.yaml (final settings)
and overrides.yaml (what you typed). Results JSON still goes to out_dir (default results/), as with src.train.
Prefer one run per command, one GPU per tmux window. Don't edit cards while runs that use them are starting.
