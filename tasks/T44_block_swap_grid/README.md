# T44 · Which pretrained block can stand in for which? Full 12 x 12 block swap grid (no training)

From: voice session 2026-11-20 (wave 3)
Notion: https://notion.so/41e38c73470581cea1affdbdc5d9c541

> **In plain words:** take the full 85.08 model, pull one block out, put a copy of a different block in its place,
> and see how much accuracy survives. Do that for every pair. It shows how far one block can reach across depth, and
> whether some block other than the one we loop now would make a better looped block.

- **Model:** T37's fine-tuned 12-block ViT-Tiny (85.08), `/storage/INSLAB/Data/nrs3qy/checkpoints/itertf/T37-a_baseline_12blk_30ep.pt`, rebuilt from the model name and kwargs stored in
  the checkpoint, loaded with `strict=True`. Cross-check: the `model=12blk` card gives the same kwargs (the
  checkpoint wins if not, with a warning).
- **Indexing:** slots and blocks are numbered 1 to 12 (slot j holds timm block j - 1). Our looped block B2 is
  "block 3"; the slots our loop replaces are 3 to 12.
- **Method:** for every slot j and every block i ≠ j, score the full CIFAR-100 test set once with a copy of block i in
  slot j (132 swaps), plus the unswapped model once (the diagonal). No training, no gradients. The unswapped model
  must score 85.08 within 0.05, else the script stops. The test set is fine here: nothing is tuned on it.
- **No new `src.train` flag and no card:** plain script `swap_grid.py`. Tests:
  `PYTHONPATH=. .venv/bin/python -m pytest tasks/T44_block_swap_grid -q` (block i in slot i = unswapped logits
  exactly; the original model is unchanged after a swap; card cross-check; ranking over slots 3..12).
- **Outputs** (`results/`): `swap_grid.csv` / `.md` / `.json` (12 x 12 test top-1, rows = block, columns = slot),
  `swap_heatmap.png`, `slot3to12_ranking.csv` (each block's mean over slots 3..12, ranked). MLflow run `T44-grid-s0`
  (tags task=T44, wave=4, purpose=diagnostic, arm=grid): `diag_top1`, `best_block_mean_slots3to12`,
  `block_mean_slots3to12` per block (step = block), the files as artifacts.
- **Cost:** 133 test passes, about 25 min on one GPU.

## Launch (tmux session `itertf-T44`)
```
CUDA_VISIBLE_DEVICES=3 .venv/bin/python tasks/T44_block_swap_grid/swap_grid.py \
  --checkpoint /storage/INSLAB/Data/nrs3qy/checkpoints/itertf/T37-a_baseline_12blk_30ep.pt \
  --out-dir tasks/T44_block_swap_grid/results
```
Smoke (done 2026-12-04, 256 test images, no MLflow): all 133 passes ran and all five files were written. Its numbers
are a plumbing check only, not a result.

## Predictions (written before running, low confidence; copied verbatim from the spec)
- A band along the diagonal: neighbouring blocks stand in for each other with small losses. Far swaps collapse.
- The first block and the last one or two are the hardest slots to fill and the hardest blocks to move.
- For slots 3 to 12, the best single block is a middle one (blocks 5 to 8), not block 3, which is what we loop
  now. It beats block 3 on the mean by a few points. The band is wide rather than sharply staged, as T22 found no
  sharp stages.

**Recipe check:** [ ] yes / [x] no (decided 2026-12-04: hypothesis tasks are logged, not tuned)

## Results
Not run yet (code, cards and smoke tests: Session 3 build, 2026-12-04; real launches wait for Nithin's OK).

**Done when:** heat map + ranking + T22 note (T22 found no sharp block stages) + one line "Which block can stand in
for the most layers?", the MLflow run `T44-grid-s0` with its artifacts, and a `task-done` entry.
