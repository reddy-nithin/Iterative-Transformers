"""Session 3 cards (conf/ema, gate, halting, distill, loop_extras): each card = its src.train flags, the defaults are
current behaviour, every key has one owner, and the 14 real launch commands compose to what their task tables say."""
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.train import build_parser, parse_args
from src.train_h import cfg_to_args

CONF = Path(__file__).resolve().parents[1] / "conf"
T11D = ["--model", "unroll", "--unique-blocks", "3", "--epochs", "30", "--lr", "5e-4", "--weight-decay", "0.05",
        "--warmup-epochs", "1", "--batch-size", "128"]
TEACHER = "/storage/INSLAB/Data/nrs3qy/checkpoints/itertf/T37-a_baseline_12blk_30ep.pt"
NEW_GROUPS = ("ema", "gate", "halting", "distill", "loop_extras")
ALL_GROUPS = ("model", "recipe", "loss", *NEW_GROUPS)
NEW_DESTS = ("ema_decay", "cls_gate", "cls_gate_bias", "kl_settle_weight", "loop_scales", "registers", "distill",
             "teacher_checkpoint", "distill_weight", "distill_tau", "path_cls_weight", "path_beta")
DISTILL_CARDS = ("final_cls", "final_logits", "path_tf_quarter", "path_tf_half", "path_off_quarter", "path_off_half",
                 "path_full_readout")

CARD_FLAGS = {
    ("ema", "none"): [], ("ema", "decay0p999"): ["--ema-decay", "0.999"],
    ("gate", "none"): [], ("gate", "literal"): ["--cls-gate", "literal"], ("gate", "whole"): ["--cls-gate", "whole"],
    ("gate", "mlp_only"): ["--cls-gate", "mlp_only"],
    ("halting", "none"): [], ("halting", "kl_settle_0p1"): ["--kl-settle-weight", "0.1"],
    ("halting", "kl_settle_1p0"): ["--kl-settle-weight", "1.0"],
    ("loop_extras", "none"): [], ("loop_extras", "scales"): ["--loop-scales"],
    ("loop_extras", "registers"): ["--registers", "4"],
    ("distill", "none"): [],
    **{("distill", card): ["--distill", card, "--teacher-checkpoint", TEACHER] for card in DISTILL_CARDS},
}


def compose_overrides(overrides: list[str]):
    """The final config for these overrides (Compose API, absolute conf/ path)."""
    with initialize_config_dir(config_dir=str(CONF), version_base="1.3"):
        return compose("train", overrides=overrides)


def without_mlflow(namespace) -> dict:
    return {k: v for k, v in vars(namespace).items() if not k.startswith("mlflow")}


def test_every_card_file_is_listed():
    on_disk = {(group, path.stem) for group in NEW_GROUPS for path in (CONF / group).glob("*.yaml")}
    assert on_disk == set(CARD_FLAGS)


# --- 1. each card = its flags -------------------------------------------------------------------------------------

@pytest.mark.parametrize("group, card", sorted(CARD_FLAGS))
def test_card_equals_its_flags(group, card):
    got = without_mlflow(cfg_to_args(compose_overrides([f"{group}={card}"])))
    expected = without_mlflow(parse_args(T11D + CARD_FLAGS[group, card]))
    assert got.keys() == expected.keys()
    for key, value in expected.items():
        assert got[key] == value, key
        assert type(got[key]) is type(value), key


# --- 2. defaults = current behaviour ------------------------------------------------------------------------------

def test_defaults_are_current_behaviour():
    got = vars(cfg_to_args(compose_overrides([])))
    defaults = vars(build_parser().parse_args(["--model", "unroll"]))
    for dest in NEW_DESTS:
        assert got[dest] == defaults[dest], dest


# --- 3. key ownership ---------------------------------------------------------------------------------------------

def test_key_ownership():
    dests = {a.dest for a in build_parser()._actions if a.option_strings}
    owner: dict[str, str] = {}
    for group in ALL_GROUPS:
        key_sets = []
        for path in sorted((CONF / group).glob("*.yaml")):
            assert path.read_text().splitlines()[0] == "# @package _global_", path
            keys = set(OmegaConf.load(path).keys())
            assert keys <= dests, (path, keys - dests)
            key_sets.append(keys)
            for key in keys:
                assert owner.setdefault(key, group) == group, (key, owner[key], group)
        if group in NEW_GROUPS:
            assert all(keys == key_sets[0] for keys in key_sets), group
    main = OmegaConf.load(CONF / "train.yaml")
    assert not set(owner) & set(main.keys())
    assert list(main.defaults)[-1] == "_self_"


# --- 4. the 14 launch commands compose ----------------------------------------------------------------------------

CKPT = "/storage/INSLAB/Data/nrs3qy/itertf-runs/checkpoints/"


def launch(task: str, folder: str, arm: str, group_card: str, checkpoint: str) -> list[str]:
    """Overrides of one real launch command (the base command in the Session 3 spec)."""
    run = f"{task}-{arm}-s0"
    return ["model=2p10", "recipe=t11d", "loss=final_only", "ema=decay0p999", group_card,
            f"out_dir=tasks/{folder}/results", f"tag=_{run}", f"save_checkpoint={CKPT}{checkpoint}",
            "mlflow.enabled=true", f"mlflow.run_name={run}", f"mlflow.tags.task={task}", "mlflow.tags.wave=4",
            "mlflow.tags.purpose=hypothesis", f"mlflow.tags.arm={arm}"]


BASE = dict(cls_gate="none", kl_settle_weight=0.0, distill="none", loop_scales=False, registers=0, ema_decay=0.999)
RUNS = [
    ("T43", "T43_cls_gate", "a", "gate=literal", "T43-a_gate_literal_30ep.pt", dict(cls_gate="literal")),
    ("T43", "T43_cls_gate", "b", "gate=whole", "T43-b_gate_whole_30ep.pt", dict(cls_gate="whole")),
    ("T43", "T43_cls_gate", "c", "gate=mlp_only", "T43-c_gate_mlp_only_30ep.pt", dict(cls_gate="mlp_only")),
    ("T42", "T42_kl_settle_loss", "a", "halting=kl_settle_0p1", "T42-a_kl_settle_0.1_30ep.pt",
     dict(kl_settle_weight=0.1)),
    ("T42", "T42_kl_settle_loss", "b", "halting=kl_settle_1p0", "T42-b_kl_settle_1.0_30ep.pt",
     dict(kl_settle_weight=1.0)),
    ("T45", "T45_loop_room_scales_vs_registers", "a", "loop_extras=scales", "T45-a_loop_scales_30ep.pt",
     dict(loop_scales=True)),
    ("T45", "T45_loop_room_scales_vs_registers", "b", "loop_extras=registers", "T45-b_registers4_30ep.pt",
     dict(registers=4)),
    *[("T33", "T33_distill_vit_tiny_cls", arm, f"distill={card}", f"T33-{arm}_{card}_30ep.pt", dict(distill=card))
      for arm, card in zip("abcdefg", DISTILL_CARDS)],
]


@pytest.mark.parametrize("task, folder, arm, group_card, checkpoint, changed", RUNS,
                         ids=[f"{r[0]}-{r[2]}" for r in RUNS])
def test_launch_command_composes(task, folder, arm, group_card, checkpoint, changed):
    args = cfg_to_args(compose_overrides(launch(task, folder, arm, group_card, checkpoint)))
    for key, value in {**BASE, **changed}.items():
        assert getattr(args, key) == value, key
    assert args.tag == f"_{task}-{arm}-s0"
    assert args.save_checkpoint == CKPT + checkpoint
    assert args.mlflow is True and args.mlflow_run_name == f"{task}-{arm}-s0"
    assert args.mlflow_tags == f"task={task},wave=4,purpose=hypothesis,arm={arm}"
    assert args.teacher_checkpoint == (TEACHER if task == "T33" else None)
    assert (args.epochs, args.lr, args.unique_blocks, args.body_loops, args.seed) == (30, 5e-4, 3, None, 0)


def test_fourteen_runs():
    assert len(RUNS) == 14
