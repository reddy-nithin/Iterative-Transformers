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

## Results (run 2026-12-04, 17:23 to 17:48, GPU 3, one pass of the full 10,000-image CIFAR-100 test set per cell)
Unswapped model: **85.08** (check passed). MLflow run `T44-grid-s0` FINISHED with all files as artifacts.

![swap heat map](results/swap_heatmap.png)

**How to read this.** *Axes:* rows = which pretrained block we copy (1 to 12); columns = which slot in the 12-block
model we put the copy into (the block that was there is removed). *Marks:* each cell is the test top-1 (%) of the
whole model with that one swap, no retraining; the bright diagonal is the unswapped model (85.08). *What to look
for:* bright cells off the diagonal mean "this block can stand in for that one"; dark cells mean the swap breaks
the model. *Takeaway:* the middle blocks (4 to 8) can stand in for each other and for every later slot with a
loss of 10 to 20 points, while blocks 1, 2 and 12 cannot stand in for anything.

**Which block is the best stand-in for the slots our loop fills (3 to 12)?** Mean top-1 over slots 3 to 12,
leaving out each block's own slot (its own slot is the unswapped 85.08 and would flatter blocks 3 to 12 against
blocks 1 and 2):

| Rank | Block | Mean top-1, slots 3-12 without own slot | | Rank | Block | Mean |
|---|---|---|---|---|---|---|
| 1 | 5 | 66.50 | | 7 | 3 (**the block we loop now**) | 57.35 |
| 1 | 7 | 66.50 | | 8 | 10 | 44.85 |
| 3 | 8 | 66.12 | | 9 | 11 | 38.02 |
| 4 | 4 | 65.25 | | 10 | 2 | 32.53 |
| 5 | 6 | 64.30 | | 11 | 12 | 23.28 |
| 6 | 9 | 59.55 | | 12 | 1 | 22.12 |

(`slot3to12_ranking.csv` and the MLflow metric `block_mean_slots3to12` keep the own slot in; that order is the same
at the top: b7 68.36, b5 68.36, b8 68.01, ..., b3 60.12.)

Other numbers from the same grid:
- Swaps between neighbours (blocks one apart) keep 59.7 on average; swaps four or more apart keep 34.8.
- How easy each slot is to fill (mean over the 11 other blocks): slots 1 to 3 are the hardest (5.2, 15.3, 20.5),
  slots 10 to 12 the easiest (68.6, 74.7, 80.4). Slot 12 can take **any** block, even block 1, and keep 78 to 81:
  the last block adds little that the head can't do without.
- How well each block travels (mean over the 11 other slots): block 1 (21.1) and block 12 (19.3) the worst, block 5
  (57.9) the best.
- Slot 8 is an odd dip: every other block loses more there (36.4 mean) than in slots 7 or 9 (45.9, 55.4).

**Predictions vs result:**
- Band along the diagonal, far swaps collapse: **yes** (59.7 vs 34.8 above).
- First block and last one or two are the hardest slots to fill and hardest blocks to move: **half right.** Block 1
  and block 12 are the hardest blocks to move, and slot 1 is the hardest slot to fill. But the last slots are the
  *easiest* to fill, not the hardest.
- Best stand-in for slots 3 to 12 is a middle block (5 to 8), not block 3, by a few points: **yes on which block, but
  the gap is bigger than predicted: about 9 points** (66.50 vs 57.35).
- Wide band rather than sharp stages (T22, which found no sharp block stages in the CLS geometry): **mostly yes.**
  Blocks 4 to 8 form one wide group that swaps well among itself (65 to 75 inside it). The edges are sharp, though:
  blocks 1 and 2 belong to no group, and blocks 10 to 12 only work in late slots.

**Size of the result: big for the question asked, but only a hint for training.** The 9-point gap between blocks 5/7
and block 3 is far larger than any noise here (each number is a deterministic pass over 10,000 test images, one
model). But this is a zero-shot test of one trained 12-block model: it says which pretrained block *already* does the
work of the most later blocks, not which block would train best when looped 10 times. The natural follow-up is a
short 2+10 run looping block 5 or 7 instead of block 3 (same recipe as T11-d). This is the "try a middle block"
caution from the project's first plan, now with a number behind it.

**One line: Which block can stand in for the most layers?** Block 5 and block 7 (tied at 66.5% mean over slots 3 to
12), about 9 points better than block 3, the one we loop now (57.4%).
