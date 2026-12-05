"""conf/tune.yaml and the args builder of src.tune (Session 4, spec 11.2 and 6.1)."""
import pytest
from omegaconf import OmegaConf
from omegaconf.errors import MissingMandatoryValue

from src.train import parse_args
from src.tune import base_args, build_trial_args
from tests.tune_support import compose_tune

T11D = ["--epochs", "30", "--lr", "5e-4", "--weight-decay", "0.05", "--warmup-epochs", "1", "--batch-size", "128"]
CARD_FLAGS = {
    "2p10": ["--model", "unroll", "--unique-blocks", "3"],
    "3p4": ["--model", "unroll", "--unique-blocks", "4", "--body-loops", "4"],
    "2p4": ["--model", "unroll", "--unique-blocks", "3", "--body-loops", "4"],
    "12blk": ["--model", "baseline"],
}
SET_BY_TUNE = {"out_dir", "tag", "save_checkpoint", "mlflow", "mlflow_tags", "mlflow_experiment", "mlflow_run_name"}


@pytest.mark.parametrize("card", sorted(CARD_FLAGS))
def test_cards_compose_with_float_bounds(card):
    cfg, choices = compose_tune([f"model={card}"])
    assert choices["model"] == card and card in cfg.tune.layout_info
    for knob in ("lr", "weight_decay"):
        assert isinstance(cfg.tune.search[knob].low, float) and isinstance(cfg.tune.search[knob].high, float)


@pytest.mark.parametrize("key", ["tune.study.name", "tune.tags.task", "tune.tags.wave", "tune.tags.purpose"])
def test_mandatory_values(key):
    cfg, _ = compose_tune([], tags=False)
    with pytest.raises(MissingMandatoryValue):
        OmegaConf.select(cfg, key, throw_on_missing=True)


def test_base_args_strips_tune_block():
    cfg, _ = compose_tune([])
    args = vars(base_args(cfg))
    assert "tune" not in args and not any(key.startswith("tune") for key in args)
    assert args["mlflow"] is False and args["mlflow_tags"] is None


@pytest.mark.parametrize("card", ["2p10", "12blk", "3p4"])
def test_args_match_cli(card):
    cfg, _ = compose_tune([f"model={card}"])
    ours = vars(build_trial_args(cfg, lr=5.0e-4, weight_decay=0.05, warmup_epochs=1, out_dir="x", tag="_t",
                                 save_checkpoint=None))
    expected = vars(parse_args(CARD_FLAGS[card] + T11D))
    assert set(ours) == set(expected)
    differing = {k for k in expected if ours[k] != expected[k]} - SET_BY_TUNE
    assert not differing, {k: (ours[k], expected[k]) for k in differing}


def test_build_trial_args_is_new_and_leaves_base_unchanged():
    cfg, _ = compose_tune([])
    before = vars(base_args(cfg))
    trial = build_trial_args(cfg, lr=1.0e-3, weight_decay=0.1, warmup_epochs=2, out_dir="o", tag="_t",
                             save_checkpoint="c.pt", epochs=3)
    assert (trial.lr, trial.weight_decay, trial.warmup_epochs, trial.epochs) == (1.0e-3, 0.1, 2, 3)
    assert vars(base_args(cfg)) == before and before["lr"] == 5.0e-4
