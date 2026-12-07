#!/usr/bin/env bash
# T46: what stops changing after loop 4? (no training). Collect per-loop CLS change + right/wrong for the 4 models,
# analyse, then plot. Usage (repo root, tmux, one GPU):  CUDA_VISIBLE_DEVICES=N bash tasks/T46_what_stops_after_loop4/run.sh
# Env: PYTHON. SMOKE=1: first 500 test / held-out images, results in results/smoke, no sanity check, no MLflow.
set -euo pipefail

TASK_DIR="tasks/T46_what_stops_after_loop4"
PYTHON="${PYTHON:-.venv/bin/python}"
SMOKE="${SMOKE:-0}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo "set CUDA_VISIBLE_DEVICES to one idle GPU first" >&2
    exit 2
fi
if [[ ! -d "$TASK_DIR" ]]; then
    echo "run this from the repo root (no $TASK_DIR here)" >&2
    exit 2
fi

extra=(--mlflow)
out="$TASK_DIR/results"
if [[ "$SMOKE" == "1" ]]; then
    extra=(--limit 500)
    out="$TASK_DIR/results/smoke"
fi
mkdir -p "$out"

echo "[run] T46 on GPU $CUDA_VISIBLE_DEVICES ($(date '+%F %T')), commit $(git rev-parse --short HEAD)"
PYTHONPATH=. "$PYTHON" "$TASK_DIR/cls_change.py" "${extra[@]}" --out-dir "$out" 2>&1 | tee "$out/cls_change.log"
PYTHONPATH=. "$PYTHON" "$TASK_DIR/plot.py" --results "$out" 2>&1 | tee "$out/plot.log"
echo "[run] T46 done ($(date '+%F %T')) EXIT 0"
