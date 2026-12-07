#!/bin/bash
# 把 skill 自带的「输入数据 + 本流程用到的脚本」铺到工作区。
#
# 为什么要有白名单：只铺**本流程真正用到的**脚本。`cp scripts/*` 是危险的——
# 一旦将来 scripts/ 里再放进别的（归档/实验）脚本，就会被无差别撒到工作区根，
# 既污染别人的工作区，也容易让人误用。
#
# 用法：bash deploy.sh <工作区> [N]
#   N = 每维条数，默认 20（也可用环境变量 VBENCH_PER_DIM；CLI 优先）
set -eu
WORK=${1:?用法: deploy.sh <工作区路径> [N]}
N=${2:-${VBENCH_PER_DIM:-20}}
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
SKILL=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

if [ ! -e "$WORK" ]; then
  # 不存在就创建（workflow.md 里让人换新目录，照抄会踩；这里直接建）
  mkdir -p "$WORK" || { echo "[ERROR] 无法创建工作区: $WORK" >&2; exit 1; }
  echo "[deploy] 工作区不存在，已创建: $WORK"
elif [ ! -d "$WORK" ]; then
  echo "[ERROR] 目标存在但不是目录: $WORK" >&2; exit 1
elif [ ! -w "$WORK" ]; then
  echo "[ERROR] 工作区不可写: $WORK" >&2; exit 1
fi

SUBSET="$WORK/subset_${N}perdim"
# 脚本铺在工作区根：这样脚本内 `_default_root()` / 自动发现都能自然工作。
# （曾尝试收进 .vbench-skill/ 子目录，结果脚本基准、驱动路径、文档三处都要跟着改，
#   漏一处主线就断；工作区根本就是这些脚本的原位。）
mkdir -p "$SUBSET"/{official_vbench,logs}

# 输入数据，两份：
#   ① 全集 full_meta.json（944 条）→ 铺到工作区根，作为 make_subset_meta.py 的默认源。
#      这样 N≠20 时**不需要外部文件**（skill 自带全集）。
#   ② 本 N 的 prompt 子集 → 铺到 $SUBSET/。N=20 是自带成品；其它 N 先用全集生成。
if [ -f "$SKILL/assets/full_meta.json" ]; then
  cp -p "$SKILL/assets/full_meta.json" "$WORK/"
else
  echo "[deploy] 警告: skill 缺 assets/full_meta.json —— N≠20 时无法生成子集" >&2
fi

ASSET_META="$SKILL/assets/full_meta_${N}.json"
if [ -f "$ASSET_META" ]; then
  cp -p "$ASSET_META" "$SKILL/assets/tasks_template.json" "$SUBSET/"
else
  echo "[deploy] assets/ 里没有 full_meta_${N}.json（只自带 N=20）；请用自带全集生成："
  echo "[deploy]   python3 make_subset_meta.py --per-dim $N --out $SUBSET/full_meta_${N}.json"
  cp -p "$SKILL/assets/tasks_template.json" "$SUBSET/"
fi

# —— 官方包：小体积（约 2.4M），随 skill 分发，避免换机后必须 pip 安装 vbench。
OFFICIAL_PKG="$WORK/VBench-official-pkg"
if [ "${VBENCH_REFRESH_PACKAGE:-0}" = "1" ] && [ -e "$OFFICIAL_PKG" ]; then
  rm -rf "$OFFICIAL_PKG"
  echo "[deploy] VBENCH_REFRESH_PACKAGE=1: 已删除旧官方包，准备刷新"
fi
if [ -d "$SKILL/assets/VBench-official-pkg/vbench" ]; then
  if [ -e "$OFFICIAL_PKG" ]; then
    echo "[deploy] 保留已有官方包: $OFFICIAL_PKG"
    echo "[deploy]   若该目录来自旧版本（含固定路径硬编码），请删除它或设 VBENCH_REFRESH_PACKAGE=1 后重跑 deploy。"
  else
    cp -a "$SKILL/assets/VBench-official-pkg" "$OFFICIAL_PKG"
    echo "[deploy] 已复制官方 VBench 包 -> $OFFICIAL_PKG"
  fi
else
  echo "[deploy] 警告: skill 缺 assets/VBench-official-pkg；将依赖宿主 pip 安装的 vbench" >&2
fi

# —— 本流程真正用到的脚本（白名单）——
mkdir -p "$WORK/assets"
cp -p "$SKILL/assets/report_benchmark.json" "$WORK/assets/"
SCRIPTS=(
  report_pdf.py finish_report.py
  official_eval_dim.py                    # 逐维评测主脚本
  setup_env.sh                            # 环境/依赖安装入口（换机第一步）
  download_weights.sh                     # 权重下载入口（调用官方 init_submodules）
  make_subset_meta.py                     # 从全集生成每维 N 条 meta（N≠20 用）
  make_tasks_20perdim.py                  # 由 prompt 集生成 tasks
  h3_endpoints.py                         # 运行时 H3 端点发现（local/ssh/http 自适应）
  generation_devices.py                   # 生成设备自动盘点 + 交互选择
  gen_worker_20perdim.py                  # 三配置生成驱动（每次启动选择设备）
  make_ha_view.py                         # 通用 human_action 软链接
  aggregate_official_vbench_20perdim.py   # 三配置汇总（expect 由 meta 推断）
  export_scores_json.py                   # 导出最终分数 JSON
  verify_provenance.py                    # 来源校验
  run_official_all_20perdim.sh            # 某 config 的全 16 维驱动
  run_official_all_docker.sh              # fresh GPU 容器 wrapper：自检 + 结果验证 + 自动重试
  run_official_all_perdim_docker.sh       # 每维 fresh GPU 容器：规避长容器中途丢 GPU
  vbench_gpu_doctor.sh                    # 运行时 GPU/依赖/bundled vbench 自检
  verify_vbench_results.sh                # 维度结果完整性验证（缺 result.json 立即失败）
)

copied=0; kept=0; missing_scripts=()
for b in "${SCRIPTS[@]}"; do
  if [ -e "$WORK/$b" ]; then
    kept=$((kept + 1))          # 不覆盖工作区已有版本
  elif [ -e "$SKILL/scripts/$b" ]; then
    cp -p "$SKILL/scripts/$b" "$WORK/" && copied=$((copied + 1))
  else
    missing_scripts+=("$b")     # task-17 尚未落地时不算致命
  fi
done

echo "[deploy] 工作区 : $WORK"
echo "[deploy] per-dim: $N (subset_${N}perdim)"
echo "[deploy] 脚本   : 铺在工作区根（$copied 新铺 / ${#SCRIPTS[@]} 白名单；不覆盖已有）"
echo "[deploy] 输入   : full_meta.json（全集，铺到工作区根）+ full_meta_${N}.json / tasks_template.json -> $SUBSET/"
echo "[deploy]         新铺 $copied 个，已存在保留 $kept 个（白名单共 ${#SCRIPTS[@]} 个）"
echo "[deploy] 环境   : 换机后先运行 bash $WORK/setup_env.sh --root $WORK；再按需 bash $WORK/download_weights.sh"
echo "[deploy] 说明   : 白名单外的脚本不会被铺"
if [ ${#missing_scripts[@]} -gt 0 ]; then
  echo "[deploy] 警告   : 以下白名单脚本 skill 里还没有（等 task-17）: ${missing_scripts[*]}" >&2
fi
