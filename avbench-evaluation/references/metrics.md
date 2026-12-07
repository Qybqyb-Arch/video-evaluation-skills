# 评分模块、模型与环境

本包已将 11 个提示词文件逐项与官方提交 `1049eabac472d479fe5feeb1ee202961f8e0982a` 核对。准备评分时读该提交或所选版本的 `README.md`、`docs/environment_reproducibility.md`、`environments/` 及各模块的 `batch_eval.py --help`。官方入口为不同模块使用独立环境。可复用已有环境，也可依据模块依赖创建符合本机 Python、驱动和算子要求的环境。记录每项实际解释器、评分设备、权重版本或校验值。GPU 型号、显存门槛及路径由实测决定。

## 默认六项

环境规格都在上游 `environments/`。所列模型是评分依赖；生成视频的模型由本次任务决定。

| 指标与方向 | 模块 ID · 规格文件 | 需加载的模型或资源 | 有效数 |
|---|---|---|---|
| Vis ↑ | q_align · visual_quality.yml | Q-Align，`q-future/one-align` 与对应 tokenizer、图像预处理 | 成功评分的视频数 |
| Aud (PQ) ↑ | audiobox · audio_quality.yml | AudioBox-Aesthetics，`facebook/audiobox-aesthetics`，音轨解码器 | 有 PQ 分的视频数 |
| AV ↓ | syncformer · avsync.yml | Synchformer，官方实验 `24-01-04T16-39-21` 对应的配置和检查点 | 有音画偏移值的视频数，单位秒 |
| Lip ↓ | syncnet · lipsync.yml | SyncNet `syncnet_v2.model`、S3FD `sfd_face.pth`、FFmpeg | 通过官方 `conf_th=1.0` 的轨迹数，偏移单位帧 |
| Lo-Phy ↑ | videophy · low_level_physics.yml | `videophysics/videophy_2_auto` 的实际模型分片与处理器，任务 `pc` | 成功评分的视频数 |
| Face ↑ | facial · facial_consistency.yml | InsightFace `buffalo_l`、ONNX Runtime 可用后端，官方 `prompts_expected_faces/` 标注 | 有标签且满足检测条件的计分视频数 |

检查权重时按模块 README 中的实际下载来源和加载路径，特别核对大文件是否为真正分片。离线评分端可提前准备缓存。对本机不支持的后端，优先复用同机或远程可执行官方实现的环境。更换权重、阈值、音频预处理或评分算法会改变结果口径。

## 完整评测所需的另外五项

| 指标 ↑ | 官方模块 / 环境规格 | 额外依赖与样本条件 |
|---|---|---|
| Text | eval/Ocr / text_rendering_quality.yml | OCR 引擎与 Gemini 辅助评审，按文字要求与实际文字出现情况筛选 |
| Music | eval/music_check / pitch_accuracy.yml | Basic Pitch 与 Gemini 提示词约束，官方限定乐器教程类 |
| Speech | eval/speech / speech_quality.yml | Faster-Whisper large-v3 与 Gemini 评审 |
| Hi-Phy | eval/gemini_phy / mllm.yml | 该提交配置的 Gemini 评审模型、物理问题及视频 |
| Holistic | eval/plot_matching / mllm.yml | Gemini，对照原提示词与生成视频 |

需要外部评审时先核对模块的 API、服务模型、可用凭证和数据传输条件。凭证由执行环境提供。上游总控脚本对各模块的凭证检查方式不同，逐项查看原始输出和错误。调用未成功或没有符合条件的样本时列明原因。以另一种评审模型做的结果标作独立实验。

## 如何读分数

Scheme-2 将基础单模态、跨模态、细粒度三个组分别赋权 0.2、0.2、0.6。前两组各 2 项，末组 7 项，各组内部等权。Vis ×100、PQ ×10、Lo-Phy ×20；AV 和 Lip 按上游阈值 0.5 秒和 8 帧做反向线性归一化，各项限制在 0–100。六项均有效时，指标数覆盖是 6/11，权重覆盖是 57.14%。两者分开报告。可用项的加权和除以可用项权重得到部分指标参考分。

零分与无有效样本需分别记录。同步轨迹达不到置信阈值可以使 Lip 的 n 为 0；Face 会跳过部分无预期人脸或未检测到人脸的视频。报告保留有效数、单位、异常和原始路径。若当前样本的视频解码或推理失败，单列失败原因。[官方指标和聚合实现](https://github.com/microsoft/AVGen-Bench/blob/1049eabac472d479fe5feeb1ee202961f8e0982a/aggregate_score.py)
