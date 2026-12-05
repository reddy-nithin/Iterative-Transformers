"""Write the fixed 5,000-image validation split of the CIFAR-100 TRAIN set to splits/val_seed0.json (run once).

Stratified: exactly 50 images per class. rng = numpy.random.default_rng(0); for each class c in 0..99 in order, take
the first 50 of rng.permutation(indices of class c); concatenate and sort. The file is never regenerated: a new
split would shift every future val number. tests/test_tune_data.py pins its SHA-256.

    .venv/bin/python scripts/make_val_split.py [--root data] [--out splits/val_seed0.json]
"""
import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

N_TOTAL, PER_CLASS, N_CLASSES, SEED = 50000, 50, 100, 0
LABEL_CHECKS, LABEL_CHECK_SEED = 200, 1
METHOD = ("stratified: rng=numpy.random.default_rng(0); for c in 0..99: rng.permutation(where(targets==c))[:50]; "
          "sorted")


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="data")
    parser.add_argument("--out", default="splits/val_seed0.json")
    return parser.parse_args()


def train_labels(root: str) -> list[int]:
    """CIFAR-100 train labels in torchvision's order."""
    from torchvision.datasets import CIFAR100
    return list(CIFAR100(root=root, train=True, download=False).targets)


def check_label_order(root: str, targets: list[int]) -> None:
    """The labels timm serves for 200 random indices must equal torchvision's (same image order)."""
    from timm.data import create_dataset
    dataset = create_dataset("torch/cifar100", root=root, split="train")
    picks = np.random.default_rng(LABEL_CHECK_SEED).choice(N_TOTAL, LABEL_CHECKS, replace=False)
    mismatched = [int(i) for i in picks if dataset[int(i)][1] != targets[int(i)]]
    if mismatched:
        raise SystemExit(f"timm and torchvision label orders differ at indices {mismatched[:10]}: stop, write a gotcha")


def stratified_indices(targets: list[int]) -> list[int]:
    """50 indices per class, drawn as METHOD says, sorted."""
    rng = np.random.default_rng(SEED)
    labels = np.array(targets)
    picks = [rng.permutation(np.flatnonzero(labels == c))[:PER_CLASS] for c in range(N_CLASSES)]
    return sorted(int(i) for i in np.concatenate(picks))


def per_class_counts(indices: list[int], targets: list[int]) -> np.ndarray:
    """Number of val images per class."""
    return np.bincount(np.array(targets)[indices], minlength=N_CLASSES)


def main() -> None:
    """Check, draw, write once, print the SHA-256 and the class counts."""
    args = parse_args()
    out = Path(args.out)
    if out.exists():
        print(f"{out} exists; the split is never regenerated", file=sys.stderr)
        sys.exit(1)
    targets = train_labels(args.root)
    if len(targets) != N_TOTAL:
        raise SystemExit(f"expected {N_TOTAL} train labels, got {len(targets)}")
    check_label_order(args.root, targets)
    indices = stratified_indices(targets)
    counts = per_class_counts(indices, targets)
    if len(indices) != PER_CLASS * N_CLASSES or counts.min() != PER_CLASS or counts.max() != PER_CLASS:
        raise SystemExit(f"bad split: {len(indices)} indices, per-class min {counts.min()} max {counts.max()}")
    record = {"dataset": "torch/cifar100", "split": "train", "n_total": N_TOTAL, "n_val": len(indices),
              "per_class": PER_CLASS, "seed": SEED, "method": METHOD,
              "created": datetime.date.today().isoformat(), "indices": indices}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record) + "\n")
    print(f"wrote {out}: {len(indices)} indices, per class min {counts.min()} max {counts.max()}")
    print(f"label order check: {LABEL_CHECKS} indices agree between timm and torchvision")
    print(f"sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
