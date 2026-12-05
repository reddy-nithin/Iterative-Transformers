"""Data for src.tune: the fixed 45k / 5k split of the CIFAR-100 TRAIN set.

Why this file exists (read before editing): `src.train_core.run_training(args)` without `loaders=` falls back to
`src.data.make_loaders`, whose second loader is timm's "validation" split, which for CIFAR-100 IS THE TEST SET. A
tuning study scored that way would tune on test. So tune runs always pass the loaders built here:
- train = the 45,000 TRAIN images not in splits/val_seed0.json, WITH training augmentation;
- val   = the 5,000 TRAIN images in splits/val_seed0.json, WITHOUT augmentation (a second, separate dataset object,
          so the val images never get random crops or flips).
Both Subsets carry the marks `itertf_role` ("tune_train" / "tune_val") and `split_sha256`; src.tune refuses loaders
without them. The only split this file ever asks timm for is the training split (a test in tests/test_tune_guard.py
checks the source).
"""
import hashlib
import json
from pathlib import Path

import torch
from timm.data import create_dataset, create_transform, resolve_data_config
from torch.utils.data import DataLoader, Subset

from src.models import build
from src.train import model_kwargs

VAL_SPLIT_FILE = "splits/val_seed0.json"
DATASET = "torch/cifar100"
TRAIN_SPLIT = "train"
N_TRAIN_IMAGES = 50000
ROLE_TRAIN, ROLE_VAL = "tune_train", "tune_val"

_DATA_CONFIG_CACHE: dict[tuple, dict] = {}


def load_val_indices(path: str = VAL_SPLIT_FILE) -> tuple[list[int], str]:
    """(sorted val indices into the CIFAR-100 TRAIN split, sha256 of the file). Raises ValueError unless the file
    has exactly n_val unique ints, all in [0, n_total), and split == "train"."""
    raw = Path(path).read_bytes()
    record = json.loads(raw)
    if record.get("split") != TRAIN_SPLIT:
        raise ValueError(f"{path}: split must be {TRAIN_SPLIT!r}, got {record.get('split')!r}")
    indices, n_val, n_total = record["indices"], record["n_val"], record["n_total"]
    if not all(isinstance(i, int) and not isinstance(i, bool) for i in indices):
        raise ValueError(f"{path}: indices must be ints")
    if len(indices) != n_val or len(set(indices)) != n_val:
        raise ValueError(f"{path}: expected {n_val} unique indices, got {len(indices)} ({len(set(indices))} unique)")
    if min(indices) < 0 or max(indices) >= n_total:
        raise ValueError(f"{path}: indices must lie in [0, {n_total})")
    return sorted(indices), hashlib.sha256(raw).hexdigest()


def tune_data_config(args) -> dict:
    """resolve_data_config({}, model=<a throwaway CPU copy of the run's model>), cached per model + kwargs.

    run_training builds its own model after the loaders exist, so the data settings (224 px, mean/std) are read from
    a copy built with pretrained=False (the data config comes from the model's default config, not its weights).
    """
    kwargs = model_kwargs(args)
    key = (args.model, json.dumps(kwargs, sort_keys=True, default=str))
    if key not in _DATA_CONFIG_CACHE:
        model = build(args.model, pretrained=False, **kwargs)
        _DATA_CONFIG_CACHE[key] = dict(resolve_data_config({}, model=model))
        del model
    return dict(_DATA_CONFIG_CACHE[key])


def _train_split_dataset(root: str, transform):
    """One fresh CIFAR-100 TRAIN dataset object with its own transform."""
    split = TRAIN_SPLIT
    assert split == "train", "tune data must only ever come from the CIFAR-100 training split"
    dataset = create_dataset(DATASET, root=root, split=split, download=True)
    dataset.transform = transform
    return dataset


def _subset_of(indices: list[int], size: int, seed: int) -> list[int]:
    """`size` indices drawn from `indices` with a fresh generator seeded `seed` (smoke runs only)."""
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(indices), generator=generator)[:size].tolist()
    return [indices[i] for i in order]


def _marked_subset(dataset, indices: list[int], role: str, sha: str) -> Subset:
    """A Subset carrying the marks src.tune checks before training."""
    subset = Subset(dataset, indices)
    subset.itertf_role = role
    subset.split_sha256 = sha
    return subset


def _loader(dataset, batch_size: int, num_workers: int, training: bool) -> DataLoader:
    """Same DataLoader settings as src.data.make_loaders."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=training, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), drop_last=training,
                      persistent_workers=num_workers > 0)


def make_tune_loaders(data_cfg: dict, root: str = "data", batch_size: int = 128, num_workers: int = 4,
                      split_file: str = VAL_SPLIT_FILE, subset: int = 0,
                      seed: int = 0) -> tuple[DataLoader, DataLoader]:
    """(train loader over the 45k non-val images WITH augmentation, val loader over the 5k val images WITHOUT)."""
    train_ds = _train_split_dataset(root, create_transform(**data_cfg, is_training=True))
    val_ds = _train_split_dataset(root, create_transform(**data_cfg, is_training=False))
    if len(train_ds) != N_TRAIN_IMAGES or len(val_ds) != N_TRAIN_IMAGES:
        raise ValueError(f"expected {N_TRAIN_IMAGES} CIFAR-100 train images, got {len(train_ds)} / {len(val_ds)}")
    val_idx, sha = load_val_indices(split_file)
    train_idx = sorted(set(range(len(train_ds))) - set(val_idx))
    if subset > 0:
        train_idx = _subset_of(train_idx, subset, seed)
        val_idx = _subset_of(val_idx, min(subset, len(val_idx)), seed)
    train = _marked_subset(train_ds, train_idx, ROLE_TRAIN, sha)
    val = _marked_subset(val_ds, val_idx, ROLE_VAL, sha)
    return _loader(train, batch_size, num_workers, True), _loader(val, batch_size, num_workers, False)
