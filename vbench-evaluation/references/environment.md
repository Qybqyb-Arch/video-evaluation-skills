# 评估机环境与权重

先在实际评分环境验证已有依赖与目标维度。下文给出的 Linux/Bash 安装方式适用于匹配该环境的主机；其他环境可按相同依赖和评分入口选择自己的安装方式。只需查询模型时直接阅读“按维度准备模型”。在 Linux CUDA 主机运行，Windows 智能体可以使用有 GPU 直通的 WSL2 或指定的远程 Linux 环境。生成视频可以使用其他设备。先检查 `nvidia-smi`、可用磁盘、Python、git、wget、unzip；最终打包需要 zip，视频解码排查可用 FFmpeg；源码编译 Detectron2 还需要 C++ 编译器和匹配的 CUDA toolkit（检查 `nvcc --version`）。CPU 主机可以整理素材，官方根目录评估入口使用 CUDA。

## 从开发仓库安装

把 WORK 设置为该任务的新目录；已有官方 checkout 可直接设置 REPO。使用用户指定的提交或分支，复现历史运行时 checkout 记录的 SHA。示例选择 Python 3.10 与 cu118，对已有兼容环境可跳过创建和安装。

```bash
set -e
WORK="${WORK:-$PWD/vbench-work}"
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
REPO="$WORK/VBench"
git clone https://github.com/Vchitect/VBench.git "$REPO"  # 仅首次
cd "$REPO"
git rev-parse HEAD | tee "$WORK/vbench-commit.txt"
python3.10 -m venv "$WORK/venv"
source "$WORK/venv/bin/activate"
python -m pip install -U pip setuptools wheel
python -m pip install 'numpy<2' torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu118 --extra-index-url https://pypi.org/simple
python -c 'import torch, torchvision; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
python -m pip install --no-build-isolation -e .
# 全 16 维或 GRiT 相关维度需要 Detectron2
python -m pip install --no-build-isolation 'detectron2@git+https://github.com/facebookresearch/detectron2.git'
python -m pip check
python evaluate.py --help
python -c 'import vbench, decord; print(vbench.__file__)'
```

`vbench.__file__` 应指向本次 checkout。上游 setup.py 会检查 PyTorch 可见的 CUDA 版本，当前接受 11.6、11.7、11.8、12.1。根据本机 GPU 架构、驱动和工具链选择受支持且匹配的 torch/torchvision 组合；上面的 wheel 组合是一个示例。本版核对的官方提交为 `fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490`。若源码更新，以该提交的 setup.py、requirements.txt 和实际 import 为准。环境通过后保存 `python -m pip freeze > "$WORK/requirements-resolved.txt"`。

## 按维度准备模型

| 维度 | 评估时使用的模型或资源 |
|---|---|
| subject_consistency | DINO ViT-B/16；本地模式还需 DINO 仓库代码 |
| background_consistency、appearance_style | OpenAI CLIP ViT-B/32 |
| aesthetic_quality | CLIP ViT-L/14 和 LAION aesthetic predictor 线性层 |
| imaging_quality | MUSIQ 的 SPAQ 权重（pyiqa） |
| dynamic_degree | RAFT 的 raft-things 权重 |
| motion_smoothness | AMT-S 权重和仓库自带的 YAML |
| temporal_flickering | 闪烁计算本身无需学习权重，标准集的静态筛选需要 RAFT |
| object_class、multiple_objects、color、spatial_relationship | GRiT dense-caption/object-detection 权重、Detectron2 和 bert-base-uncased tokenizer |
| scene | Tag2Text Swin；同时准备 bert-base-uncased 的模型和 tokenizer |
| human_action | UMT ViT-L Kinetics-400 分类权重与仓库类别表 |
| temporal_style、overall_consistency | ViCLIP InternVid-10M-FLT 和配套词表 |

缓存目录可以放在数据盘。在启动 Python 前设置：

```bash
export VBENCH_CACHE_DIR="${VBENCH_CACHE_DIR:-$WORK/cache/vbench}"
export TORCH_HOME="${TORCH_HOME:-$WORK/cache/torch}"
export HF_HOME="${HF_HOME:-$WORK/cache/huggingface}"
mkdir -p "$VBENCH_CACHE_DIR" "$TORCH_HOME" "$HF_HOME"
```

联网运行会按维度加载模型。想提前准备某一项，可以从仓库根目录执行以下命令，将维度换成本次所需项。该步骤准备初始化阶段的文件；模型构造时还可能加载词表、美学线性层或文本模型。

```bash
python -c 'from vbench.utils import init_submodules; print(init_submodules(["dynamic_degree"], local=True))'
```

离线机按当前提交的 `pretrained/*/model_path.txt`、`vbench/utils.py` 和对应维度模块核对文件名及缓存布局。推荐在联网机用同一提交、相同缓存配置、`--load_ckpt_from_local True` 对所需维度实际跑一次，再复制缓存和运行环境。该参数指定加载路径，缺文件时有些分支仍会调用 wget 或 Git。下载失败时记录维度、URL 和缺失文件，核对大小或发布方哈希后重新运行该维度。

[上游安装说明](https://github.com/Vchitect/VBench#installation) · [预训练模型目录](https://github.com/Vchitect/VBench/tree/master/pretrained) · [权重解析实现](https://github.com/Vchitect/VBench/blob/master/vbench/utils.py)
