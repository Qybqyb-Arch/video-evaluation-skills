# 评分环境与权重

1. 获取或定位 [官方源码](https://github.com/Vchitect/VBench/tree/master/VBench-2.0)。进入含 `evaluate.py` 和 `vbench2/` 的子目录，记录提交。读该提交的 `README.md`、`requirement.txt`、`pretrained/` 下载说明和 `vbench2/utils.py::init_submodules`。在源码变化时比较 `vbench2/VBench2_full_info.json` 与本技能随附版本；若采纳新版，可向计划脚本传 `--meta` 并复核计分规则。内置全量识别以随包版本为准。
2. 在评分端选独立 Python 环境。核对用作参考的官方环境为 Python 3.10、PyTorch 2.5.1 / torchvision 0.20.1、CUDA 11.8、FFmpeg 4.x；部分维度使用 flash-attention、MMCV 编译算子或仓库内的 Instance_detector。按设备、驱动和 Python ABI 匹配二进制包。操作系统的包管理器、虚拟环境工具和启动命令由智能体选择。
3. 按下表及 [逐维对照](metrics.md) 准备所需权重，优先复用已核验缓存。从当前源码的加载路径和权重索引核验配置、分片、tokenizer、视觉编码器及检测器。上游默认缓存为用户目录下的 `.cache/vbench2`，指定其他缓存时把同一路径传给验证和评分脚本。记录模型仓库 revision 或文件校验值。
4. 在评分解释器中执行 `"EVAL_PYTHON" "SKILL/scripts/verify_env.py" --repo "REPO" --cache "CACHE" --dimensions Camera_Motion`。输出设备和模块导入情况。随后用一组真实视频加载权重并评分，以发现坏分片、解码、显存或算子问题。该版本官方入口使用 PyTorch 的 CUDA 设备接口。对其他后端，以该维度实际算子、模型加载和烟测结果判断。评分端可独立于智能体所在的 Windows、Linux 或 macOS 主机。

| 使用位置 | 主要权重及缓存线索 |
|---|---|
| 12 个视频问答维度 | `lmms-lab/LLaVA-Video-7B-Qwen2`，对应视觉塔和配置 |
| 其中四个双模型维度 | 另需 `Qwen/Qwen2.5-7B-Instruct` |
| Human_Anatomy | YOLO-World XL、CLIP 文本编码器、`anomaly_detector/{human,face,hand}.pth` |
| Human_Identity | `arcface/resnet18_110.pth` 和 RetinaFace 检查点 |
| Camera_Motion | CoTracker 代码及 cotracker2 检查点 |
| Diversity | torchvision 的 VGG19 权重 |
| Instance_Preservation | 实例检测适配器及其 Qwen2.5-VL-3B 基座，核对 ms-swift 实际使用的缓存 |
| Multi-View_Consistency | `raft_model/models/raft-things.pth`、CoTracker、仓库内 Dense_match 实现 |

可从上游 `pretrained/*/download.sh` 获取来源和目标位置，在目标平台用合适的下载工具实现同样的缓存布局。部分资源还由 torchvision、torch.hub 或 Transformers 加载。离线端提前准备并逐维验证。遇到已知依赖或路径问题时查阅 [兼容说明](compat-notes.md)。[官方权重说明](https://github.com/Vchitect/VBench/tree/master/VBench-2.0#pretrained_models)
