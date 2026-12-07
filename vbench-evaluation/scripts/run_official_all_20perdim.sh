#!/bin/bash
# 三配置（steps20/35/50）每维 N 条的官方 VBench 逐维驱动。
#
# 用法：
#   bash run_official_all_20perdim.sh <CFG> <GPU> [N]
#   CFG ∈ steps20|steps35|steps50；GPU 为物理卡号（如 0）
#   N   每维条数，默认 20；也可用 PER_DIM / VBENCH_PER_DIM 环境变量
#
# 可覆盖的环境变量：
#   VBENCH_ROOT       工作区根（默认脚本所在目录；也可传第 4 个位置参数）
#   VBENCH_PYTHON     默认解释器（默认 python3；venv 模式可用 <root>/venv/bin/python）
#   VBENCH_EVAL_PYTHON      16 维质量步骤的解释器（默认 $VBENCH_PYTHON）
#   VBENCH_SUBSET     数据目录（默认 $ROOT/subset_${N}perdim）
#   VBENCH_META       prompt 集（默认 $SUBSET/full_meta_${N}.json）
#   VBENCH_OUTDIR     输出根（默认 $SUBSET/official_vbench）
#   VBENCH_CACHE_DIR / VBENCH_HF_HOME / VBENCH_TORCH_HOME  透传给 official_eval_dim.py
#
# 脚本会把所有路径显式传给 official_eval_dim.py，不再依赖固定挂载点。
set -u

CFG=${1:?config: steps20|steps35|steps50}
GPU=${2:?gpu index}
N=${3:-${VBENCH_PER_DIM:-${PER_DIM:-20}}}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=${VBENCH_ROOT:-${4:-$SCRIPT_DIR}}
PYTHON_BIN=${VBENCH_PYTHON:-python3}
# 分步解释器：默认全部回落到 $VBENCH_PYTHON（向后兼容）；可各自覆盖。
EVAL_PYTHON=${VBENCH_EVAL_PYTHON:-$PYTHON_BIN}
SUBSET=${VBENCH_SUBSET:-$ROOT/subset_${N}perdim}
META=${VBENCH_META:-$SUBSET/samples_meta.json}
if [[ ! -f "$META" && -z "${VBENCH_META:-}" ]]; then META="$SUBSET/full_meta_${N}.json"; fi
OUTDIR=${VBENCH_OUTDIR:-$SUBSET/official_vbench}
EVAL_SCRIPT=${VBENCH_EVAL_SCRIPT:-$ROOT/official_eval_dim.py}

case "$N" in
  ''|*[!0-9]*)
    echo "[ERROR] N 必须是非负整数: $N" >&2
    exit 2
    ;;
esac
if [ "$N" -lt 1 ]; then
  echo "[ERROR] N 必须 >= 1: $N" >&2
  exit 2
fi

# 兼容：脚本可能被直接放进 root，也可能仍在某 skill 的 scripts/ 下。
if [ ! -f "$EVAL_SCRIPT" ] && [ -f "$SCRIPT_DIR/official_eval_dim.py" ]; then
  EVAL_SCRIPT="$SCRIPT_DIR/official_eval_dim.py"
fi
if [ ! -f "$EVAL_SCRIPT" ]; then
  echo "[ERROR] 找不到 official_eval_dim.py: $EVAL_SCRIPT" >&2
  echo "        请先运行 deploy.sh 部署到 $ROOT，或用 VBENCH_EVAL_SCRIPT 指定路径。" >&2
  exit 2
fi

DIMS=(subject_consistency background_consistency temporal_flickering motion_smoothness \
      dynamic_degree aesthetic_quality imaging_quality temporal_style overall_consistency \
      object_class multiple_objects color spatial_relationship appearance_style \
      human_action scene)

mkdir -p "$SUBSET/logs" "$OUTDIR"
LOG=$SUBSET/logs/official_${CFG}_driver.log
echo "[$(date '+%F %T')] START $CFG on GPU $GPU (per_dim=$N, root=$ROOT)" >> "$LOG"
fail=0

if [ ! -f "$META" ]; then
  echo "[ERROR] 缺少公共 prompt 集: $META" | tee -a "$LOG" >&2
  echo "        先运行: bash $ROOT/deploy.sh $ROOT $N" | tee -a "$LOG" >&2
  echo "        或指定 VBENCH_META / 用 make_subset_meta.py 生成。" | tee -a "$LOG" >&2
  exit 2
fi

# 解释器预检：给用户尽早、清晰的报错，而不是等到 import 阶段。
if ! "$EVAL_PYTHON" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' >/dev/null 2>&1; then
  echo "[ERROR] $EVAL_PYTHON 无法 import torch 或 CUDA 不可用。" | tee -a "$LOG" >&2
  echo "        请先运行 $ROOT/setup_env.sh，或设置 VBENCH_EVAL_PYTHON/VBENCH_PYTHON 指向已有 CUDA 环境。" | tee -a "$LOG" >&2
  exit 2
fi
echo "[$(date '+%F %T')] interpreters: eval=$EVAL_PYTHON (base=$PYTHON_BIN)" | tee -a "$LOG"

for d in "${DIMS[@]}"; do
  echo "[$(date '+%F %T')] BEGIN $CFG $d python=$EVAL_PYTHON" >> "$LOG"
  # 必须显式传 --meta / --video-root / --ha-root；新版脚本的默认映射也已参数化，
  # 但显式传参能避免不同部署布局下的静默错评。
  echo "[driver] eval_python=$EVAL_PYTHON" >> "$SUBSET/logs/official_${CFG}_${d}.log"
  CUDA_VISIBLE_DEVICES=$GPU "$EVAL_PYTHON" "$EVAL_SCRIPT" \
    --root "$ROOT" --per-dim "$N" \
    --config "$CFG" --dim "$d" \
    --meta "$META" \
    --video-root "$SUBSET/videos_$CFG" \
    --ha-root "$SUBSET/ha_view/$CFG" \
    --out-dir "$OUTDIR" --force \
    >> "$SUBSET/logs/official_${CFG}_${d}.log" 2>&1
  rc=$?
  [ "$rc" -ne 0 ] && fail=$((fail + 1))
  echo "[$(date '+%F %T')] END $CFG $d rc=$rc" >> "$LOG"
done
echo "[$(date '+%F %T')] ALL DONE $CFG failures=$fail" >> "$LOG"
rc=$([ "$fail" -gt 0 ] && echo 1 || echo 0)

# 结果自检：任何维度没产出 result.json 都视为失败，避免静默写出 missing 汇总。
if [ "${VBENCH_SKIP_VERIFY:-0}" != "1" ]; then
  VERIFY_SCRIPT=${VBENCH_VERIFY_SCRIPT:-$ROOT/verify_vbench_results.sh}
  if [ ! -f "$VERIFY_SCRIPT" ] && [ -f "$SCRIPT_DIR/verify_vbench_results.sh" ]; then
    VERIFY_SCRIPT="$SCRIPT_DIR/verify_vbench_results.sh"
  fi
  if [ -f "$VERIFY_SCRIPT" ]; then
    bash "$VERIFY_SCRIPT" --root "$ROOT" --config "$CFG" --per-dim "$N" >> "$LOG" 2>&1 || rc=1
  else
    echo "[WARN] verify script not found; result completeness not checked" >> "$LOG"
  fi
fi
if [[ -d "$OUTDIR/$CFG" ]]; then
  "${BENCH_REPORT_PYTHON:-$PYTHON_BIN}" "$SCRIPT_DIR/finish_report.py" --results-dir "$OUTDIR/$CFG" --meta "$META" --scope "提示词子集" --config "$CFG" --model "${VBENCH_MODEL_NAME:-}" --out "$OUTDIR/$CFG/report.pdf" || rc=1
fi
exit $rc
