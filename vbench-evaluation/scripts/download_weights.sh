#!/usr/bin/env bash
# =============================================================================
# download_weights.sh -- 下载 VBench 0.1.5 16 维评测权重到可迁移的 cache 目录。
#
# 权重不入 skill（约 8.3G）。本脚本调用 bundled 官方包的 init_submodules(local=True)
# 下载缺失权重；额外下载 scene 维所需的本地 BERT 目录。
#
# 用法：
#   bash download_weights.sh --root /data/vbench --python /data/vbench/venv/bin/python
#   bash download_weights.sh --root /data/vbench --dims scene,color --verify-only
#
# 依赖：wget、git、unzip（官方 init_submodules 会调用它们下载/解压）。
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${VBENCH_ROOT:-}"
PYTHON_BIN="${VBENCH_PYTHON:-python3}"
CACHE_DIR="${VBENCH_CACHE_DIR:-}"
HF_HOME_DIR="${VBENCH_HF_HOME:-}"
PKG_DIR="${VBENCH_PKG_DIR:-}"
PYLIB="${VBENCH_PYLIB:-}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
DIMS="${VBENCH_DIMS:-all}"
CLI_ROOT=""
VERIFY_ONLY=0
SKIP_BERT=0

usage() {
  sed -n '2,16p' "$0"
  cat <<'USAGE'

Options:
  --root DIR          工作区根，默认脚本目录
  --python PATH       带 vbench 依赖的解释器，默认 python3
  --cache-dir DIR     权重缓存，默认 <root>/vbench_cache
  --hf-home DIR       HuggingFace 缓存，默认 <root>/hf_cache
  --pkg-dir DIR       官方包目录，默认 <root>/VBench-official-pkg
  --pylib DIR         旧版 vendored 依赖层（可选）
  --dims LIST         逗号分隔维度或 all（默认 all）
  --hf-endpoint URL   BERT 下载镜像，默认 https://huggingface.co
  --skip-bert         不下载 scene 的本地 BERT
  --verify-only       只检查文件和 import，不下载缺失权重
  -h, --help          显示帮助
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --root) CLI_ROOT="${2:?}"; shift 2 ;;
    --python) PYTHON_BIN="${2:?}"; shift 2 ;;
    --cache-dir) CACHE_DIR="${2:?}"; shift 2 ;;
    --hf-home) HF_HOME_DIR="${2:?}"; shift 2 ;;
    --pkg-dir) PKG_DIR="${2:?}"; shift 2 ;;
    --pylib) PYLIB="${2:?}"; shift 2 ;;
    --dims) DIMS="${2:?}"; shift 2 ;;
    --hf-endpoint) HF_ENDPOINT="${2:?}"; shift 2 ;;
    --skip-bert) SKIP_BERT=1; shift ;;
    --verify-only) VERIFY_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] 未知参数: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$ROOT" ]]; then
  if [[ -n "${CLI_ROOT:-}" ]]; then
    ROOT="$CLI_ROOT"
  elif [[ -f "$SCRIPT_DIR/official_eval_dim.py" && ! -d "$SCRIPT_DIR/../assets/VBench-official-pkg" ]]; then
    ROOT="$SCRIPT_DIR"
  elif [[ -f "$SCRIPT_DIR/../official_eval_dim.py" ]]; then
    ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
  elif [[ -d "$SCRIPT_DIR/../assets/VBench-official-pkg" ]]; then
    echo "[ERROR] 检测到在 skill 的 scripts/ 目录直接运行 download_weights.sh。" >&2
    echo "        请先 deploy 到可写工作区，或用 --root <工作区> 指定目标。" >&2
    exit 2
  else
    ROOT="$(pwd)"
  fi
fi

if [[ -z "$CACHE_DIR" ]]; then CACHE_DIR="$ROOT/vbench_cache"; fi
if [[ -z "$HF_HOME_DIR" ]]; then HF_HOME_DIR="$ROOT/hf_cache"; fi
if [[ -z "$PKG_DIR" ]]; then
  if [[ -d "$ROOT/VBench-official-pkg/vbench" ]]; then
    PKG_DIR="$ROOT/VBench-official-pkg"
  elif [[ -d "$SCRIPT_DIR/../assets/VBench-official-pkg/vbench" ]]; then
    PKG_DIR="$(cd "$SCRIPT_DIR/../assets/VBench-official-pkg" && pwd)"
  else
    echo "[ERROR] 找不到 VBench-official-pkg。请先 deploy.sh，或用 --pkg-dir 指定。" >&2
    exit 2
  fi
fi

if [[ -z "$PYLIB" && -d "$ROOT/vbench_pylib" ]]; then
  PYLIB="$ROOT/vbench_pylib"
fi

mkdir -p "$CACHE_DIR" "$HF_HOME_DIR"

if [[ "$VERIFY_ONLY" != "1" ]]; then
  missing_tools=()
  command -v wget >/dev/null 2>&1 || missing_tools+=(wget)
  command -v git >/dev/null 2>&1 || missing_tools+=(git)
  command -v unzip >/dev/null 2>&1 || missing_tools+=(unzip)
  if (( ${#missing_tools[@]} > 0 )); then
    echo "[ERROR] 缺少系统工具: ${missing_tools[*]}" >&2
    echo "  Ubuntu/Debian: sudo apt-get install -y ${missing_tools[*]}" >&2
    echo "  RHEL/CentOS:   sudo yum install -y ${missing_tools[*]}" >&2
    exit 2
  fi
fi

echo "[download] root=$ROOT"
echo "[download] pkg=$PKG_DIR"
echo "[download] cache=$CACHE_DIR"
echo "[download] hf_home=$HF_HOME_DIR"
echo "[download] dims=$DIMS verify_only=$VERIFY_ONLY"

export PYTHONPATH="$PKG_DIR${PYLIB:+:$PYLIB}${PYTHONPATH:+:$PYTHONPATH}"
export VBENCH_CACHE_DIR="$CACHE_DIR"
export VBENCH_BERT_LOCAL="$CACHE_DIR/bert-base-uncased-local"
export HF_HOME="$HF_HOME_DIR"
export HF_HUB_CACHE="$HF_HOME_DIR/hub"
export TORCH_HOME="$CACHE_DIR/torch_home"
export HF_ENDPOINT="$HF_ENDPOINT"
export TRANSFORMERS_OFFLINE=0
export HF_HUB_OFFLINE=0

"$PYTHON_BIN" - "$DIMS" "$SKIP_BERT" "$VERIFY_ONLY" <<'PY'
import os
import sys
import time
import urllib.request
from pathlib import Path

dims_arg, skip_bert_arg, verify_only_arg = sys.argv[1], sys.argv[2], sys.argv[3]
skip_bert = skip_bert_arg == "1"
verify_only = verify_only_arg == "1"
cache = Path(os.environ["VBENCH_CACHE_DIR"])
hf_endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")

ALL_DIMS = [
    "subject_consistency", "background_consistency", "temporal_flickering",
    "motion_smoothness", "dynamic_degree", "aesthetic_quality", "imaging_quality",
    "temporal_style", "overall_consistency", "object_class", "multiple_objects",
    "color", "spatial_relationship", "appearance_style", "human_action", "scene",
]
if dims_arg.strip().lower() == "all":
    dims = ALL_DIMS
else:
    dims = [d.strip() for d in dims_arg.split(",") if d.strip()]
unknown = [d for d in dims if d not in ALL_DIMS]
if unknown:
    raise SystemExit(f"[ERROR] 未知维度: {unknown}")

def _download(url, dest, attempts=5):
    dest = Path(dest)
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"[download] have {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url} -> {dest}")
    last = None
    for i in range(1, attempts + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "vbench-portable/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                while True:
                    chunk = r.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            if dest.stat().st_size > 0:
                return
        except Exception as e:  # noqa: BLE001
            last = e
            if dest.exists():
                try:
                    dest.unlink()
                except OSError:
                    pass
            print(f"[download] attempt {i}/{attempts} failed: {e!r}")
            time.sleep(2 * i)
    raise RuntimeError(f"下载失败: {url}: {last!r}")

# scene 维优先准备本地 BERT，避免 HF cache 迁移问题。
if "scene" in dims and not skip_bert:
    bert_dir = cache / "bert-base-uncased-local"
    files = [
        "config.json", "vocab.txt", "tokenizer.json", "tokenizer_config.json",
        "pytorch_model.bin",
    ]
    print(f"[download] BERT -> {bert_dir}")
    for name in files:
        url = f"{hf_endpoint}/bert-base-uncased/resolve/main/{name}"
        if not verify_only:
            _download(url, bert_dir / name)
        else:
            p = bert_dir / name
            print(("[OK]   " if p.is_file() and p.stat().st_size > 0 else "[MISS] ") + str(p))

if verify_only:
    primary = {
        "background_consistency": ["clip_model/ViT-B-32.pt"],
        "aesthetic_quality": ["clip_model/ViT-L-14.pt", "aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth"],
        "human_action": ["umt_model/l16_ptk710_ftk710_ftk400_f16_res224.pth"],
        "motion_smoothness": ["amt_model/amt-s.pth"],
        "dynamic_degree": ["raft_model/models/raft-things.pth"],
        "imaging_quality": ["pyiqa_model/musiq_spaq_ckpt-358bb6af.pth"],
        "object_class": ["grit_model/grit_b_densecap_objectdet.pth"],
        "multiple_objects": ["grit_model/grit_b_densecap_objectdet.pth"],
        "color": ["grit_model/grit_b_densecap_objectdet.pth"],
        "spatial_relationship": ["grit_model/grit_b_densecap_objectdet.pth"],
        "scene": [
            "caption_model/tag2text_swin_14m.pth",
            "bert-base-uncased-local/config.json",
            "bert-base-uncased-local/vocab.txt",
            "bert-base-uncased-local/tokenizer.json",
            "bert-base-uncased-local/tokenizer_config.json",
            "bert-base-uncased-local/pytorch_model.bin",
        ],
        "temporal_style": ["ViCLIP/ViClip-InternVid-10M-FLT.pth", "ViCLIP/bpe_simple_vocab_16e6.txt.gz"],
        "overall_consistency": ["ViCLIP/ViClip-InternVid-10M-FLT.pth", "ViCLIP/bpe_simple_vocab_16e6.txt.gz"],
        "appearance_style": ["clip_model/ViT-B-32.pt"],
        "subject_consistency": ["dino_model/dino_vitbase16_pretrain.pth"],
    }
    missing = []
    for d in dims:
        for rel in primary.get(d, []):
            if not (cache / rel).exists():
                missing.append((d, rel))
    if missing:
        print("[verify] 缺失权重:")
        for d, rel in missing:
            print(f"  MISSING {d:24s} {rel}")
        sys.exit(1)
    print("[verify] verify-only mode：请求维度主权重齐全。")
    sys.exit(0)

# 官方 init_submodules 不会下载但运行时会临时下载/依赖的小文件，先显式准备。
extra_files = {
    "aesthetic_quality": [
        ("aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth",
         "https://github.com/LAION-AI/aesthetic-predictor/blob/main/sa_0_4_vit_l_14_linear.pth?raw=true"),
    ],
    "temporal_style": [
        ("ViCLIP/bpe_simple_vocab_16e6.txt.gz",
         "https://raw.githubusercontent.com/openai/CLIP/main/clip/bpe_simple_vocab_16e6.txt.gz"),
    ],
    "overall_consistency": [
        ("ViCLIP/bpe_simple_vocab_16e6.txt.gz",
         "https://raw.githubusercontent.com/openai/CLIP/main/clip/bpe_simple_vocab_16e6.txt.gz"),
    ],
}
for d in dims:
    for rel, url in extra_files.get(d, []):
        _download(url, cache / rel)

# 调用 bundled 官方包；它会把缺失权重下载到 VBENCH_CACHE_DIR 并创建 torch_home 等目录。
from vbench.utils import init_submodules  # noqa: E402
for d in dims:
    print(f"\n[download] === {d} ===")
    try:
        init_submodules([d], local=True, read_frame=False)
        print(f"[download] {d}: ok")
    except Exception as e:  # noqa: BLE001
        print(f"[download] {d}: FAIL: {e!r}", file=sys.stderr)
        raise
print("\n[download] all done")
PY
