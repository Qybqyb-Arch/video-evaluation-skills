# 环境、评分模型与输入图

## 官方参考图缓存

仅列清单可离线进行。首次正式使用标准图文配对时，技能用 Python 标准库从 VBench 官方 Google Drive 获取约 2.46 GB 的 `crop.zip`，保存在当前用户的缓存目录，并按任务解出对应比例的图片。预留图包和解出图片所需的空间。同一缓存中的后续任务、新模型或其他预制比例可以离线使用。中断后重新执行原命令，会在服务器支持时续传。图片归档来源见[官方数据下载脚本](https://github.com/Vchitect/VBench/blob/master/vbench2_beta_i2v/download_data.sh)。

给所有入口设置环境变量 `VBENCH_I2V_IMAGE_CACHE` 可选择其他磁盘或共用目录。离线主机可以复制完整缓存，或直接为生成、校验和评分指定已有的 `--image-root`。在没有预制裁剪的比例下，沿用下文的官方原图裁剪流程，并显式指定生成的目录。

若 Google Drive 暂时限流，保留 `crop.zip.part`，稍后重跑同一命令。已有官方 `crop.zip` 也可直接放进缓存目录。准备完成后，每次读取会按归档记录核对所需图片，修复损坏的解出文件。

## 在哪台机器做什么

任务规划、清单核对和汇总用 Python 3.9+。视频解码检查调用 FFmpeg。生成端需要能接受参考图和文本的模型或服务。评分端需要能执行所选官方维度的 Python 环境。这三部分可以在同一台机器，也可以各自部署。跨机传递清单、图片指纹和原始视频字节，在目标机器重新解析文件路径。

在选定评分环境取得官方仓库副本。本包按提交 `fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490` 核对。复现时检出该提交，网络受限可用相同提交的本地源码和缓存。采用新提交时比对 I2V 元数据、维度列表、模型加载函数与计分常量。需要用新版元数据时将仓库的 `vbench2_beta_i2v/vbench2_i2v_full_info.json` 传给规划器的 `--meta`。[官方仓库](https://github.com/Vchitect/VBench)

1. 读选定提交的根 `README.md`、`requirements.txt`、`setup.py` 以及 `vbench2_beta_i2v/README.md`。识别当前主机可用的 PyTorch 后端和对应的 torch/torchvision 组合，在独立环境安装上游依赖。可从源码目录用该环境的 Python 执行 `-m pip install -e .`。再核查所选维度的导入，例如 decord、OpenCV、DreamSim、pyiqa 和 CoTracker 使用的组件。
2. 查 `vbench2_beta_i2v/utils.py` 的 `init_submodules`，以及对应的 `compute_<维度>`。按实际加载路径准备下表的权重、配置和模型代码。缓存可通过 `--cache-dir` 指定。Torch Hub 支持 `TORCH_HOME`，DreamSim 有自己的缓存；离线时一并准备并测试。在上游尝试调用 wget、unzip 等工具时，可用本机下载解压手段预置同一文件。上游的 `local` 只作用于部分加载器。
3. 在实际评分解释器内确认导入位置指向选定仓库，测试设备张量计算、视频解码，再执行所选维度的一条真实样本。非 CUDA 后端是否可用取决于该维度涉及的算子、权重与解码库。遇到不兼容时，优先调整依赖组合，或在已有授权的兼容计算环境继续该维度。将实际报错、设备和已完成项写入报告。只改评分模型、精度或预处理就可能改变口径。
4. 按模型实际输出宽高比选官方裁剪目录。套件提供 `1-1`、`8-5`、`7-4`、`16-9`。其他受支持比例按官方说明使用 `crop_to_diff_ratio.py` 和原图元数据生成对应裁剪。把直接包含图片的目录作为 `--image-root`，生成与评分使用同一批字节。标准集包含 355 张不同参考图和 1118 个图文配对。[官方图片套件](https://drive.google.com/drive/folders/1fdOZKQ7HWZtgutCKKA7CMzOhMFUGv4Zx?usp=sharing)

| 维度 | 评分器或所需资产 |
|---|---|
| i2v_subject、subject_consistency | DINO ViT-B/16，包括 Hub 模型代码和权重。前者还读取生成时的参考图 |
| i2v_background | DreamSim 预训练模型，比较参考图与生成视频 |
| camera_motion | CoTracker2 轨迹模型与相应代码，按镜头运动类型评分 |
| background_consistency | CLIP ViT-B/32 |
| aesthetic_quality | CLIP ViT-L/14 与官方美学线性评分头 |
| imaging_quality | MUSIQ 的 SPAQ 权重，官方默认预处理 longer |
| motion_smoothness | AMT-S 配置和 amt-s.pth；检查当前 PyTorch 是否支持该 checkpoint |
| dynamic_degree | RAFT 的 raft-things.pth，逐视频结果是二值 |
| temporal_flickering | OpenCV 解码与逐帧差异，无评分权重 |

运行时沿用官方指标实现及其预处理。环境记录应足以复现每一维，包括上游提交、额外模型代码版本、权重标识、设备、解码库和生成设置。[已核对的 I2V 实现](https://github.com/Vchitect/VBench/tree/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/vbench2_beta_i2v)
