---
name: vbench-i2v-evaluation
description: 使用 Vchitect/VBench 的 VBench-I2V 对图生视频模型或已有图生视频做官方图文配对评测。适用于规划全量或抽样任务、准备首帧条件与评分权重、执行或恢复逐维评分，以及解读 I2V 条件一致性、镜头运动和视频质量结果。
---

# VBench-I2V 图生视频评测

本技能只执行 `vbench2_beta_i2v`。开始时确定用户要评的模型或已有视频、维度、每维条数、生成比例。安装时把整个 `vbench-i2v-evaluation` 文件夹放进目标智能体支持的技能目录，保留 `SKILL.md`、`scripts/`、`references/` 和 `assets/` 的相对位置，按目标智能体的方式重新加载。每次运行另选可写工作目录。

1. **确定样本。** 先读 [执行流程](references/workflow.md)，运行 `scripts/make_tasks.py`。“每维 N 条”选 N 个不同的图文配对（默认 8 对）；每对默认 5 次，用户明确指定 K 次时用 K。参数为 `--per-dim N --videos-per-prompt K`。全量取全部配对并沿用本次重复次数。任务清单记录每个视频供哪些维度使用。
2. **选择执行环境。** 读 [环境、评分模型与输入图](references/environment.md)。规划与汇总使用 Python 标准库。根据实际系统、驱动、设备和权限选择生成端与评分端，可在不同主机运行。把仓库版本、实际设备、依赖版本、权重来源记入运行记录。
3. **准备官方参考图并生成。** 标准任务直接运行 `scripts/check_inputs.py` 留存输入图指纹。省略 `--image-root` 时，首次使用会自动下载官方裁剪图包，以后从本机缓存取图；只做任务计划时跳过此步。其他生成器可用 `scripts/prepare_images.py --tasks 任务清单` 取得对应宽高比的图片目录，将清单中的参考图和原始提示词交给用户所选模型。已有官方图片可直接指定目录；已有视频按原生成记录核对配对。H3 兼容服务可用 `scripts/generate_h3.py`。
4. **小样验证后评分。** 从所选维度各取一个真实样本，使用相同版本和权重运行 `scripts/run_dim.py`，检查逐视频结果。再按正式清单逐维执行，失败维度保留错误与已完成结果，修复后补跑。
5. **交付。** 运行 `scripts/aggregate.py`，交付计划、各维覆盖数、原始分、报告及未完成项。当前实现提供 3 个条件维度、7 个质量维度。官方总分公式使用其中 9 维；`temporal_flickering` 单列。抽样结果按抽样口径解释。

标准元数据和许可随包提供。图片、评分源码和模型权重在选定环境按需准备。[官方 I2V 文档](https://github.com/Vchitect/VBench/tree/master/vbench2_beta_i2v)

## 每次评测的 PDF 交付

任务收尾时主动生成本评测集的独立 PDF，把文件路径随结果交给用户。评分前在报告解释器中确认可以导入 PyMuPDF 1.24 或更新版本。按[报告生成步骤](references/workflow.md#生成独立-pdf)完成渲染。检查 PDF 可打开，包含评测对象与工具、逐维结果、VBench-I2V官方榜单对比和雷达图。批次未完成时交付带覆盖状态的阶段报告并注明待补项。
