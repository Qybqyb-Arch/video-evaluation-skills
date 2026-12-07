# VBench-2.0 指标与无效样本规则

18 个维度，官方 `vbench_standard` 模式；评测入口 `evaluate.py`。
下表末列是技能默认使用的官方采样次数。普通维度每个 prompt 生成 3 次，Diversity 生成 20 次。

| # | 维度 | 评测模型/依赖 | 每 prompt 视频数 |
|---:|---|---|---:|
| 1 | Human_Anatomy | YOLO-World XL + 3×anomaly detector (mmdet/mmcv) | 3 |
| 2 | Human_Identity | RetinaFace + ArcFace（逐帧身份跟踪） | 3 |
| 3 | Human_Clothes | LLaVA-Video-7B-Qwen2 | 3 |
| 4 | Diversity | VGG19 | 20 |
| 5 | Composition | LLaVA-Video-7B-Qwen2 | 3 |
| 6 | Dynamic_Spatial_Relationship | LLaVA-Video-7B-Qwen2 | 3 |
| 7 | Dynamic_Attribute | LLaVA-Video-7B-Qwen2 | 3 |
| 8 | Motion_Order_Understanding | LLaVA-Video-7B-Qwen2 + Qwen2.5-7B | 3 |
| 9 | Human_Interaction | LLaVA-Video-7B-Qwen2 + Qwen2.5-7B | 3 |
| 10 | Complex_Landscape | LLaVA-Video-7B-Qwen2 + Qwen2.5-7B | 3 |
| 11 | Complex_Plot | LLaVA-Video-7B-Qwen2 + Qwen2.5-7B | 3 |
| 12 | Camera_Motion | CoTracker | 3 |
| 13 | Motion_Rationality | LLaVA-Video-7B-Qwen2 | 3 |
| 14 | Instance_Preservation | ms-swift 加载 Qwen2.5-VL-3B 基座和实例检测 LoRA | 3 |
| 15 | Mechanics | LLaVA-Video-7B-Qwen2 | 3 |
| 16 | Thermotics | LLaVA-Video-7B-Qwen2 | 3 |
| 17 | Material | LLaVA-Video-7B-Qwen2 | 3 |
| 18 | Multi-View_Consistency | RAFT + CoTracker + Dense_match | 3 |

## 官方无效样本（`video_results = -1`）

官方 scorer 在求维度均值前会剔除 `-1`。常见判定条件：

- **Human_Identity**：`frame_num < 20`。RetinaFace 必须检出恰好 1 张脸；人脸跟踪有效帧不足 20 即无效。多人/多脸、遮挡、快速运动、检测失败都会触发。
- **Human_Clothes**：第一问 `Is there only one person in the video throughout?` 回答 no → 无效。
- **Mechanics**：第一问 `Is the background of the video a space station?` 回答 no → 无效。
- **Thermotics**：第一问如 `Initially, is the sulfuric acid in a liquid state?` 回答 no → 无效。
- **Multi-View_Consistency**：
  - CoTracker 轨道分类 `judge=False` → `score_per_video=-1`；
  - 或 RAFT 动态分 `<5` → -1；
  - 或 Dense_match patch 匹配不可用 → -1。
- **Diversity**：无官方 -1 门控；上游标准组为 20 条；自定义组至少 2 条可计算成对差异。

保留官方返回的维度分，同时报告逐项有效数和无效数。各维对无效比例的处理以对应实现为准。按原计划保留无效样本；诊断性重生成另开实验。
Diversity 的结果单位是提示词组，每组一分。核对同批次的输入元数据和组内全部计划文件名。
