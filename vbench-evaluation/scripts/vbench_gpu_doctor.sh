#!/usr/bin/env bash
# Self-check VBench execution environment (host or fresh docker container).
# Key rule: never trust a long-lived `docker exec` container. A container may lose
# GPU access (NVML Unknown Error) while `docker run --rm --gpus all` still works.
set -u
ROOT="${VBENCH_ROOT:-$(pwd)}"
MODE="${VBENCH_RUN_MODE:-auto}"      # auto|host|docker
IMAGE="${VBENCH_IMAGE:-}"
PYTHON_BIN="${VBENCH_PYTHON:-}"
CONTAINER_PY="${VBENCH_CONTAINER_PYTHON:-python3}"
PYPATH="$ROOT/VBench-official-pkg"
[ -d "$ROOT/vbench_pylib" ] && PYPATH="$PYPATH:$ROOT/vbench_pylib"
[ -n "${PYTHONPATH:-}" ] && PYPATH="$PYPATH:$PYTHONPATH"
while [ $# -gt 0 ]; do
  case "$1" in
    --root) ROOT="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    -h|--help) echo "usage: $0 [--root DIR] [--mode auto|host|docker] [--image IMG] [--python PY]"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
[ -d "$ROOT" ] || { echo "[doctor] ERROR root not found: $ROOT" >&2; exit 2; }
[ -f "$ROOT/VBench-official-pkg/vbench/__init__.py" ] || { echo "[doctor] ERROR missing $ROOT/VBench-official-pkg/vbench/__init__.py; run deploy.sh" >&2; exit 2; }

if [ "$MODE" = "auto" ]; then
  if [ -n "${VBENCH_IMAGE:-}" ]; then MODE=docker
  elif [ -x "$ROOT/venv/bin/python" ]; then MODE=host
  elif [ -n "$PYTHON_BIN" ] && [ -x "$PYTHON_BIN" ]; then MODE=host
  else MODE=host; fi
fi

if [ "$MODE" = "docker" ]; then
  command -v docker >/dev/null 2>&1 || { echo "[doctor] ERROR docker not found" >&2; exit 2; }
  docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "[doctor] ERROR docker image not found: $IMAGE" >&2; exit 2; }
  echo "[doctor] mode=docker image=$IMAGE root=$ROOT"
  docker run --rm --gpus all --ipc=host -v "$ROOT:$ROOT" -w "$ROOT" \
    -e "PYTHONPATH=$PYPATH" -e "VBENCH_ROOT=$ROOT" \
    -e "VBENCH_CACHE_DIR=$ROOT/vbench_cache" -e "TORCH_HOME=$ROOT/vbench_cache/torch_home" \
    -e "VBENCH_BERT_LOCAL=${VBENCH_BERT_LOCAL:-$ROOT/vbench_cache/bert-base-uncased-local}" \
    -e "HF_HOME=$ROOT/hf_cache" -e "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" \
    "$IMAGE" bash -lc "
      set -eu
      command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L
      PY='$CONTAINER_PY'
      [ -x \"\$PY\" ] || PY=python3
      \"\$PY\" - <<'PY'
import importlib, os, sys
import torch
assert torch.cuda.is_available(), 'torch.cuda.is_available() is False'
import decord, cv2, detectron2, timm  # noqa
import vbench
assert 'VBench-official-pkg' in vbench.__file__, vbench.__file__
dims = ['subject_consistency','background_consistency','temporal_flickering','motion_smoothness','dynamic_degree','aesthetic_quality','imaging_quality','temporal_style','overall_consistency','object_class','multiple_objects','color','spatial_relationship','appearance_style','human_action','scene']
bad = []
for d in dims:
    try:
        importlib.import_module('vbench.' + d)
    except Exception as e:
        bad.append('%s:%s:%s' % (d, type(e).__name__, e))
if bad:
    raise SystemExit('[doctor] dimension import failures: ' + '; '.join(bad))
print('[doctor] python', sys.version.split()[0], 'cuda', torch.cuda.device_count(), 'vbench', vbench.__file__, 'dims=16')
PY
      test -f \"$ROOT/official_eval_dim.py\" || exit 3
      \"\$PY\" \"$ROOT/official_eval_dim.py\" --root \"$ROOT\" --config steps20 --dim scene --check-env
    "
  rc=$?; [ $rc -eq 0 ] && echo "[doctor] OK" || echo "[doctor] FAIL rc=$rc" >&2
  exit $rc
fi

# host mode
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L || true
PY="$ROOT/venv/bin/python"
[ -x "$PY" ] || PY="${PYTHON_BIN:-python3}"
echo "[doctor] mode=host python=$PY root=$ROOT"
PYTHONPATH="$PYPATH" VBENCH_ROOT="$ROOT" "$PY" - <<'PY'
import os, sys, torch
assert torch.cuda.is_available(), 'torch.cuda.is_available() is False'
import decord, cv2, detectron2, timm  # noqa
import vbench
assert 'VBench-official-pkg' in vbench.__file__, vbench.__file__
print('[doctor] python', sys.version.split()[0], 'cuda', torch.cuda.device_count(), 'vbench', vbench.__file__)
PY
rc=$?
if [ $rc -eq 0 ] && [ -f "$ROOT/official_eval_dim.py" ]; then
  PYTHONPATH="$PYPATH" VBENCH_ROOT="$ROOT" "$PY" "$ROOT/official_eval_dim.py" --root "$ROOT" --config steps20 --dim scene --check-env
  rc=$?
fi
[ $rc -eq 0 ] && echo "[doctor] OK" || echo "[doctor] FAIL rc=$rc" >&2
exit $rc
