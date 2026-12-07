#!/usr/bin/env bash
# =============================================================================
# setup_env.sh -- 为 VBench 0.1.5 评测准备可迁移的 Python 环境。
#
# 设计目标：换一台有 NVIDIA GPU / Docker 的主机后，不依赖原机的 /workspace
# 布局和预装 venv，只需要一个 Python 3.10+ 解释器即可自建评测环境。
#
# 幂等策略：
#   * 已有 venv 直接复用，不重建；
#   * 已装齐依赖时跳过 pip 网络安装流程（除非传 --force）；
#   * 权重下载由 download_weights.sh 逐文件判断，已存在就跳过；
#   * 评测脚本只在权重缺失时才触发官方代码的下载回退。
#
# 典型用法：
#   bash setup_env.sh --root /data/vbench --with-detectron2 --download-weights
#   bash setup_env.sh --root /data/vbench --verify-only      # 只检查，不安装/不联网
#   bash setup_env.sh --root /data/vbench --force-reinstall  # 强制重装 Python 依赖
#   bash setup_env.sh --root /data/vbench --no-venv --python /opt/conda/bin/python
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${VBENCH_ROOT:-}"
CLI_ROOT=""
PYTHON_BASE="${VBENCH_PYTHON_BASE:-python3}"
VENV_DIR="${VBENCH_VENV:-}"
CACHE_DIR="${VBENCH_CACHE_DIR:-}"
HF_HOME_DIR="${VBENCH_HF_HOME:-}"
USE_VENV=1
SYSTEM_SITE=1
WITH_DETECTRON2=0
DETECTRON2_WHEEL="${VBENCH_DETECTRON2_WHEEL:-}"
TORCH_SPEC="${VBENCH_TORCH_SPEC:-torch torchvision}"
TORCH_INDEX_URL="${VBENCH_TORCH_INDEX_URL:-}"
PIP_INDEX_URL="${PIP_INDEX_URL:-}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
DOWNLOAD_WEIGHTS=0
SKIP_INSTALL=0
FORCE=0

usage() {
  sed -n '2,24p' "$0"
  cat <<'USAGE'

Options:
  --root DIR                 工作区根；默认脚本目录（部署后就是 work root）
  --python CMD              基础 Python 解释器，默认 python3
  --venv DIR                创建/复用的 venv 路径，默认 <root>/venv
  --no-venv                 直接使用 --python 指定的解释器（不建 venv）
  --system-site-packages    创建 venv 时复用系统包（默认）
  --no-system-site-packages 创建干净 venv；需要自己确保 torch/torchvision 可见
  --cache-dir DIR           权重缓存，默认 <root>/vbench_cache
  --hf-home DIR             HuggingFace 缓存，默认 <root>/hf_cache
  --with-detectron2         额外安装 detectron2（完整 16 维需要，编译可能较慢）
  --detectron2-wheel PATH   detectron2 预编译 wheel 文件或 URL
  --torch-spec "PKGS"       缺 torch 时安装的 pip 规格，默认 "torch torchvision"
  --torch-index-url URL     安装 torch 的索引，如 https://download.pytorch.org/whl/cu121
  --index-url URL           全局 pip 索引，默认沿用环境/PyPI
  --download-weights        安装/检查后调用 download_weights.sh 下载权重
  --verify-only             只检查解释器/依赖，不安装、不联网（等同 --skip-deps）
  --skip-deps               保留兼容；含义同 --verify-only
  --force / --force-reinstall
                            强制运行 pip 安装流程；已有依赖时也会重装核心依赖
  -h, --help                显示帮助
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --root) CLI_ROOT="${2:?}"; shift 2 ;;
    --python) PYTHON_BASE="${2:?}"; shift 2 ;;
    --venv) VENV_DIR="${2:?}"; shift 2 ;;
    --no-venv) USE_VENV=0; shift ;;
    --system-site-packages) SYSTEM_SITE=1; shift ;;
    --no-system-site-packages) SYSTEM_SITE=0; shift ;;
    --cache-dir) CACHE_DIR="${2:?}"; shift 2 ;;
    --hf-home) HF_HOME_DIR="${2:?}"; shift 2 ;;
    --with-detectron2) WITH_DETECTRON2=1; shift ;;
    --detectron2-wheel) DETECTRON2_WHEEL="${2:?}"; shift 2 ;;
    --torch-spec) TORCH_SPEC="${2:?}"; shift 2 ;;
    --torch-index-url) TORCH_INDEX_URL="${2:?}"; shift 2 ;;
    --index-url) PIP_INDEX_URL="${2:?}"; shift 2 ;;
    --download-weights) DOWNLOAD_WEIGHTS=1; shift ;;
    --verify-only|--skip-deps) SKIP_INSTALL=1; shift ;;
    --force|--force-reinstall) FORCE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] 未知参数: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -n "$CLI_ROOT" ]]; then
  ROOT="$CLI_ROOT"
elif [[ -z "$ROOT" ]]; then
  if [[ -f "$SCRIPT_DIR/official_eval_dim.py" && ! -d "$SCRIPT_DIR/../assets/VBench-official-pkg" ]]; then
    ROOT="$SCRIPT_DIR"
  elif [[ -f "$SCRIPT_DIR/../official_eval_dim.py" ]]; then
    ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
  elif [[ -d "$SCRIPT_DIR/../assets/VBench-official-pkg" ]]; then
    echo "[ERROR] 检测到在 skill 的 scripts/ 目录直接运行 setup_env.sh。" >&2
    echo "        请先 deploy 到可写工作区，或用 --root <工作区> 指定目标。" >&2
    exit 2
  else
    ROOT="$(pwd)"
  fi
fi
ROOT="$(cd "$ROOT" 2>/dev/null && pwd || echo "$ROOT")"
[[ -d "$ROOT" ]] || mkdir -p "$ROOT"

if [[ -z "$VENV_DIR" ]]; then VENV_DIR="$ROOT/venv"; fi
if [[ -z "$CACHE_DIR" ]]; then CACHE_DIR="$ROOT/vbench_cache"; fi
if [[ -z "$HF_HOME_DIR" ]]; then HF_HOME_DIR="$ROOT/hf_cache"; fi
mkdir -p "$CACHE_DIR" "$HF_HOME_DIR"

PIP_ARGS=()
[[ -n "$PIP_INDEX_URL" ]] && PIP_ARGS+=(--index-url "$PIP_INDEX_URL")

# 决定解释器：venv 已存在就复用；不存在且需要安装则创建。
if [[ "$USE_VENV" == "1" ]]; then
  PY="$VENV_DIR/bin/python"
  if [[ ! -x "$PY" ]]; then
    if [[ "$SKIP_INSTALL" == "1" ]]; then
      echo "[ERROR] --verify-only 需要已存在的 venv: $VENV_DIR" >&2
      exit 2
    fi
    echo "[setup] 创建 venv: $VENV_DIR"
    VENV_ARGS=()
    [[ "$SYSTEM_SITE" == "1" ]] && VENV_ARGS+=(--system-site-packages)
    "$PYTHON_BASE" -m venv "${VENV_ARGS[@]}" "$VENV_DIR"
  else
    echo "[setup] 复用已有 venv: $VENV_DIR"
  fi
else
  PY="$PYTHON_BASE"
fi
command -v "$PY" >/dev/null 2>&1 || { echo "[ERROR] Python 不可执行: $PY" >&2; exit 2; }
echo "[setup] python: $("$PY" -V 2>&1)"
if ! "$PY" -m pip --version >/dev/null 2>&1; then
  echo "[ERROR] $PY 没有可用的 pip。请先安装 pip/ensurepip 后重试。" >&2
  exit 2
fi

deps_ready() {
  "$PY" - <<'PY' >/dev/null 2>&1
import importlib, sys
mods = ["torch", "torchvision", "numpy", "cv2", "transformers", "decord",
        "timm", "pyiqa", "lvis", "clip", "easydict", "omegaconf"]
for m in mods:
    try:
        importlib.import_module(m)
    except Exception:
        sys.exit(1)
sys.exit(0)
PY
}

d2_ready() {
  "$PY" -c 'import detectron2' >/dev/null 2>&1
}

NEED_D2=0
if [[ "$WITH_DETECTRON2" == "1" || -n "$DETECTRON2_WHEEL" ]]; then
  if ! d2_ready; then NEED_D2=1; fi
fi

if [[ "$SKIP_INSTALL" == "1" ]]; then
  echo "[setup] --verify-only/--skip-deps: 跳过安装。"
elif [[ "$FORCE" != "1" && "$NEED_D2" == "0" ]] && deps_ready; then
  echo "[setup] 依赖已齐全，跳过 pip 网络操作（需要强制重装请加 --force）。"
else
  echo "[setup] 依赖不完整或指定了 --force，开始安装流程。"
  if [[ "$FORCE" == "1" ]]; then
    echo "[setup] 升级 pip/setuptools/wheel"
    "$PY" -m pip install --upgrade pip setuptools wheel "${PIP_ARGS[@]}"
  fi

  if ! "$PY" -c 'import torch, torchvision' >/dev/null 2>&1; then
    echo "[setup] 当前解释器缺 torch/torchvision，尝试安装: $TORCH_SPEC"
    TORCH_ARGS=("${PIP_ARGS[@]}")
    [[ -n "$TORCH_INDEX_URL" ]] && TORCH_ARGS+=(--index-url "$TORCH_INDEX_URL")
    # shellcheck disable=SC2086
    "$PY" -m pip install $TORCH_SPEC "${TORCH_ARGS[@]}"
  fi
  if ! "$PY" -c 'import torch, torchvision' >/dev/null 2>&1; then
    echo "[ERROR] torch/torchvision 仍不可用。请用 --torch-spec/--torch-index-url 指定匹配 CUDA 的 wheel，" >&2
    echo "        或使用 --no-venv 指向已有 CUDA 环境。" >&2
    exit 2
  fi

  echo "[setup] 通过 vbench==0.1.5 的元数据安装/校验第三方依赖"
  "$PY" -m pip install --no-build-isolation "vbench==0.1.5" "${PIP_ARGS[@]}"

  # 只在 cv2 不可 import 时替换 GUI/headless；已可用则不反复卸载重装。
  if ! "$PY" -c 'import cv2' >/dev/null 2>&1; then
    echo "[setup] cv2 不可用，安装 opencv-python-headless"
    "$PY" -m pip uninstall -y opencv-python opencv-python-headless >/dev/null 2>&1 || true
    "$PY" -m pip install opencv-python-headless "${PIP_ARGS[@]}"
  else
    echo "[setup] cv2 已可用，跳过 opencv 重装"
  fi

  if [[ "$NEED_D2" == "1" ]]; then
    if [[ -n "$DETECTRON2_WHEEL" ]]; then
      echo "[setup] 安装指定 detectron2: $DETECTRON2_WHEEL"
      "$PY" -m pip install "$DETECTRON2_WHEEL" "${PIP_ARGS[@]}"
    else
      echo "[setup] 从 GitHub 安装 detectron2（需要编译，可能耗时）"
      "$PY" -m pip install --no-build-isolation "git+https://github.com/facebookresearch/detectron2.git" "${PIP_ARGS[@]}"
    fi
  elif d2_ready; then
    echo "[setup] detectron2 已存在，跳过。"
  else
    echo "[setup] 未安装 detectron2；object_class/multiple_objects/color/spatial_relationship 会不可用。"
    echo "        需要完整 16 维时请加 --with-detectron2 或 --detectron2-wheel <wheel>。"
  fi
fi

echo "[setup] 关键 import 校验"
"$PY" - <<'PY'
import importlib, sys
mods = ["torch", "torchvision", "numpy", "cv2", "transformers", "decord",
        "timm", "pyiqa", "lvis", "clip", "easydict", "omegaconf"]
bad = []
for m in mods:
    try:
        importlib.import_module(m)
    except Exception as e:
        bad.append((m, repr(e)))
try:
    import detectron2  # noqa: F401
    has_d2 = True
except Exception:
    has_d2 = False
print("[setup] import ok:", ", ".join(m for m in mods if m not in [b[0] for b in bad]) or "<none>")
for m, e in bad:
    print(f"[setup] import FAIL {m}: {e}")
print("[setup] detectron2:", "ok" if has_d2 else "missing (optional, but required for 4 object/spatial dims)")
sys.exit(1 if bad else 0)
PY

echo
echo "[setup] 完成。建议下一步："
echo "  0) 若尚未部署:    bash \"$SCRIPT_DIR/deploy.sh\" \"$ROOT\" 20"
echo "  1) 下载/校验权重: bash \"$SCRIPT_DIR/download_weights.sh\" --root \"$ROOT\" --python \"$PY\" --cache-dir \"$CACHE_DIR\""
echo "  2) 环境自检:      \"$PY\" \"$ROOT/official_eval_dim.py\" --root \"$ROOT\" --config steps20 --dim scene --check-env"

if [[ "$DOWNLOAD_WEIGHTS" == "1" ]]; then
  bash "$SCRIPT_DIR/download_weights.sh" --root "$ROOT" --python "$PY" --cache-dir "$CACHE_DIR" --hf-home "$HF_HOME_DIR"
fi
