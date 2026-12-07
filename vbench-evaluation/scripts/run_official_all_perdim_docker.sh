#!/usr/bin/env bash
# Robust VBench per-dimension driver: one fresh GPU container per dimension,
# auto-selects the GPU with most free memory (unless a numeric GPU is forced).
# usage: run_official_all_perdim_docker.sh <CFG> <GPU|auto> [N]
set -u
CFG=${1:?config: steps20|steps35|steps50}
GPU_ARG=${2:-auto}
N=${3:-${VBENCH_PER_DIM:-20}}
HOST_ROOT="${VBENCH_ROOT:-$(pwd)}"
CROOT="${VBENCH_CONTAINER_ROOT:-/workspace}"
IMAGE="${VBENCH_IMAGE:?set VBENCH_IMAGE to your CUDA evaluation image}"
CPY="${VBENCH_CONTAINER_PYTHON:-python3}"
EVAL_HOST="${VBENCH_EVAL_SCRIPT:-$HOST_ROOT/official_eval_dim.py}"
VERIFY_HOST="${VBENCH_VERIFY_SCRIPT:-$HOST_ROOT/verify_vbench_results.sh}"
cpath(){ printf '%s' "${1/#$HOST_ROOT/$CROOT}"; }
EVAL_C=$(cpath "$EVAL_HOST")
SUBSET_C="$CROOT/subset_${N}perdim"
META_C="$SUBSET_C/full_meta_${N}.json"
if [[ -f "$HOST_ROOT/subset_${N}perdim/samples_meta.json" ]]; then META_C="$SUBSET_C/samples_meta.json"; fi
VIDEOS_C="$SUBSET_C/videos_${CFG}"
HA_C="$SUBSET_C/ha_view/${CFG}"
OUT_C="$SUBSET_C/official_vbench"
OUT_HOST="$HOST_ROOT/subset_${N}perdim/official_vbench"
PYPATH="$CROOT/VBench-official-pkg:$CROOT/vbench_pylib"
[ -n "${PYTHONPATH:-}" ] && PYPATH="$PYPATH:$PYTHONPATH"
DIMS=(subject_consistency background_consistency temporal_flickering motion_smoothness \
      dynamic_degree aesthetic_quality imaging_quality temporal_style overall_consistency \
      object_class multiple_objects color spatial_relationship appearance_style human_action scene)
fail=0
docker_common=(docker run --rm --entrypoint /bin/bash --gpus all --ipc=host -v "$HOST_ROOT:$CROOT" -w "$CROOT"
  -e "PYTHONPATH=$PYPATH" -e "VBENCH_ROOT=$CROOT" -e "VBENCH_CACHE_DIR=$CROOT/vbench_cache"
  -e "TORCH_HOME=$CROOT/vbench_cache/torch_home" -e "VBENCH_BERT_LOCAL=$CROOT/vbench_cache/bert-base-uncased-local"
  -e "HF_HOME=$CROOT/hf_cache" -e "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")

select_gpu(){
  "${docker_common[@]}" "$IMAGE" -lc 'nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits' 2>/dev/null \
    | awk -F, '{gsub(/[^0-9]/,"",$1); gsub(/[^0-9]/,"",$2); print $2, $1}' | sort -nr | head -1 | awk '{print $2}'
}

valid_result(){
  local f="$1"
  python3 - "$f" "$N" <<'PY'
import json, sys, os
f, n = sys.argv[1], int(sys.argv[2])
if not os.path.exists(f) or os.path.getsize(f) == 0:
    sys.exit(1)
try:
    j = json.load(open(f, encoding="utf-8"))
except Exception:
    sys.exit(1)
if j.get("error"):
    sys.exit(1)
score = j.get("score", j.get("average_score"))
if score is None or not isinstance(score, (int, float)):
    sys.exit(1)
if j.get("n") is None or int(j["n"]) != n:
    sys.exit(1)
sys.exit(0)
PY
}

run_dim(){
  local dim="$1" attempt rc gpu cmd result_host
  result_host="$OUT_HOST/$CFG/${dim}_result.json"
  if valid_result "$result_host"; then echo "[perdim] SKIP cfg=$CFG dim=$dim (valid existing result)"; return 0; fi
  for attempt in 1 2 3; do
    if [ "$GPU_ARG" = "auto" ] || [ "$GPU_ARG" = "-1" ]; then gpu=$(select_gpu); else gpu="$GPU_ARG"; fi
    [ -n "$gpu" ] || gpu=0
    echo "[perdim] cfg=$CFG dim=$dim attempt=$attempt gpu=$gpu"
    cmd="export CUDA_VISIBLE_DEVICES=$gpu; $CPY $EVAL_C --root '$CROOT' --config '$CFG' --dim '$dim' --meta '$META_C' --video-root '$VIDEOS_C' --ha-root '$HA_C' --out-dir '$OUT_C' --force"
    "${docker_common[@]}" "$IMAGE" -lc "$cmd"
    rc=$?
    if valid_result "$result_host"; then echo "[perdim] OK cfg=$CFG dim=$dim gpu=$gpu"; return 0; fi
    echo "[perdim] FAIL cfg=$CFG dim=$dim attempt=$attempt gpu=$gpu rc=$rc" >&2
    sleep 5
  done
  return 1
}

for d in "${DIMS[@]}"; do run_dim "$d" || fail=$((fail+1)); done

if [ -f "$VERIFY_HOST" ]; then
  bash "$VERIFY_HOST" --root "$HOST_ROOT" --config "$CFG" --per-dim "$N" || fail=$((fail+1))
fi
if [[ -d "$OUT_HOST/$CFG" ]]; then
  report_script="$(dirname "$EVAL_HOST")/finish_report.py"
  "${BENCH_REPORT_PYTHON:-python3}" "$report_script" --results-dir "$OUT_HOST/$CFG" --meta "$HOST_ROOT/subset_${N}perdim/${META_C##*/}" --config "$CFG" --model "${VBENCH_MODEL_NAME:-}" --scope "提示词子集" --out "$OUT_HOST/$CFG/report.pdf" || fail=$((fail+1))
fi
[ "$fail" -eq 0 ] && { echo "[perdim] ALL OK cfg=$CFG"; exit 0; }
echo "[perdim] FAIL cfg=$CFG missing_or_failed_dims=$fail" >&2
exit 1
