#!/usr/bin/env bash
# Robust wrapper: run one VBench config in a FRESH GPU container, self-check,
# verify results, and retry once if dimensions are missing.
# usage: run_official_all_docker.sh <CFG> <GPU> [N]
set -u
CFG=${1:?config: steps20|steps35|steps50}
GPU=${2:?gpu index}
N=${3:-${VBENCH_PER_DIM:-20}}
ROOT="${VBENCH_ROOT:-$(pwd)}"
IMAGE="${VBENCH_IMAGE:?set VBENCH_IMAGE to your CUDA evaluation image}"
CPY="${VBENCH_CONTAINER_PYTHON:-python3}"
PYPATH="$ROOT/VBench-official-pkg"
[ -d "$ROOT/vbench_pylib" ] && PYPATH="$PYPATH:$ROOT/vbench_pylib"
[ -n "${PYTHONPATH:-}" ] && PYPATH="$PYPATH:$PYTHONPATH"
EVAL_SCRIPT=${VBENCH_EVAL_SCRIPT:-$ROOT/official_eval_dim.py}

echo "[run_docker] preflight cfg=$CFG root=$ROOT image=$IMAGE"
bash "$ROOT/vbench_gpu_doctor.sh" --root "$ROOT" --mode docker --image "$IMAGE" --python "$CPY" || {
  echo "[run_docker] preflight FAILED; refusing to start evaluation" >&2; exit 2; }

for attempt in 1 2; do
  echo "[run_docker] attempt $attempt cfg=$CFG gpu=$GPU N=$N"
  docker run --rm --entrypoint /bin/bash --gpus all --ipc=host -v "$ROOT:$ROOT" -w "$ROOT" \
    -e "PYTHONPATH=$PYPATH" -e "VBENCH_ROOT=$ROOT" \
    -e "VBENCH_PYTHON=$CPY" -e "VBENCH_EVAL_PYTHON=$CPY" \
    -e "VBENCH_EVAL_SCRIPT=$EVAL_SCRIPT" \
    "$IMAGE" bash -lc "cd '$ROOT' && bash '$ROOT/run_official_all_20perdim.sh' '$CFG' '$GPU' '$N'"
  rc=$?
  echo "[run_docker] driver rc=$rc"
  if bash "$ROOT/verify_vbench_results.sh" --root "$ROOT" --config "$CFG" --per-dim "$N"; then
    if [ "$rc" -ne 0 ]; then
      echo "[run_docker] scores verified but finalization failed; check PDF rendering" >&2
      exit "$rc"
    fi
    test -s "$ROOT/subset_${N}perdim/official_vbench/$CFG/report.pdf" || exit 1
    echo "[run_docker] OK cfg=$CFG"
    exit 0
  fi
  echo "[run_docker] results incomplete after attempt $attempt; retrying with a fresh container" >&2
done
echo "[run_docker] FAIL cfg=$CFG after retries" >&2
exit 2
