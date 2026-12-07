---
name: h3-inference-profiler
description: 分析 MiniMax H3 音视频推理的延迟和 GPU 瓶颈，比较优化配置。可测 HTTP 服务、现有客户端或本地 Python 流水线，按 T2VA、FL2VA、Ref2VA 和高清再生成的实际路径选点。支持阶段与逐 Block 计时、已有记录离线分析、中文 PDF 报告，附 SGLang 专用 CUDA 探针。
---

# MiniMax H3 推理性能测试

回答三个问题：请求实际走了哪条路径，用户等在哪个阶段，结论能由哪些测量复核。交付时标明任务、证据、再生成执行状态、监测范围、计时口径和缺失数据。

## 从请求选择测量范围

收到新的性能测评任务时，**在发推理请求、挂探针或启动 profiler 之前先询问并等待用户选择**：“这次要简版还是详细版？简版汇总七项性能指标；详细版还能查看阶段、逐步去噪和 Transformer Block。两种都会生成 PDF。” 用户已经明确指定版本时直接采用；同一批任务沿用已选版本。

- 简版用 `report_mode=simple`，只挂阶段级探针，并按[测量说明](references/measurement.md)取得七项指标所需的帧数、并发和请求级观测。保留 T2VA / FL2VA / Ref2VA 与高清分支的原有选点规则。
- 详细版用 `report_mode=full`，默认 detailed，按用户的问题选择 basic 或 deep。已有 trace 可直接用于报告。

### 选择执行入口

以下脚本位于本 Skill 目录，输出路径使用用户工作区。PDF 导出需要 PyMuPDF。

| 用户已有的材料或目标 | 动作 |
|---|---|
| 想先确认安装是否可用 | 执行 `python scripts/reproduce.py <输出目录>`，使用随包验收数据离线生成 GPU 报告并核对 Block 17，无需模型服务。 |
| 普通请求阶段记录 | 执行 `python scripts/report.py run.json report.pdf --mode simple` 或 `--mode full`。 |
| 请求级 GPU 探针 JSON 与同请求的阶段记录 | 先用 `scripts/convert_probe_to_forward.py` 转换探针记录，再导出 GPU 详细报告并用 `scripts/verify_block.py` 核对。完整命令见[服务接入与复验](references/deployment.md)。 |
| 有 HTTP 接口或现成的推理命令 | 用[通用采集入口](references/portable.md)发送原请求，同步 MP4 接口可直接测。任务型接口使用现有客户端完成提交、等待和下载。 |
| 能访问 Diffusers 或自建 Python 推理代码 | 用[进程内接入示例](references/portable.md)包住现有调用，在实际去噪、解码、Block 边界记录区间。 |
| 需要 SGLang 专用 GPU 探针 | 读[SGLang 接入与复验](references/deployment.md)，核对运行时版本及挂载。专用客户端发 T2VA 请求，其他任务沿用实际媒体请求。 |

1. 有已有 trace 时先按 request ID、rank 和 pass 还原调用树。有源码和可运行请求时，定位当前部署的请求归一化、Base 分派、可选再生成分支和文件落盘入口。只有配置或成品视频时，交付候选计时点和待补证据，所有耗时留空。
2. 只从 **Base 请求实际消费的外部输入** 取媒体角色。优先采用运行时已选任务，再核对输入。模型目录名、输出分辨率、提示词里提到的图片、再生成内部回灌的 Base 视频都不足以判定任务。批处理逐请求判定，批次共享 forward 另记批次 ID。

| 已确认的输入 | 路由 | 专用候选计时点 |
|---|---|---|
| 只有文本，条件清单完整 | T2VA | 跳过外部媒体准备和参考编码，保留文本编码及两路输出解码 |
| 首帧、尾帧或两者 | FL2VA | 按实际端点记录读取、缩放、关键帧编码与锚点打包；联合编码记一次并标注端点 |
| 图像、视频或音频以参考角色进入 | Ref2VA | 按实际模态记录读取、重采样、视觉或音频条件编码、参考序列打包；视频含音轨时追踪实际消费路径 |
| 媒体角色缺失、混用或有冲突 | 先查运行时分派 | 已验证的分派优先并保留冲突说明；仍不清楚则标 unknown，先测公共阶段 |

这里的角色识别只用于选计时点。特定框架对参考组合的合法性以部署自己的校验为准。拒绝的请求可测排队和校验耗时，不能产出去噪结果。

3. 从用户目标决定 `regen_policy`。默认 `auto`，在现有再生成分支入口按实际调用计时。“全链路包含高清重生成”“单测高清阶段”选 `include`；后者只在再生成作用域挂细分探针。“只看 Base”“跳过高清阶段的统计”选 `exclude`，该分支及其子调用都不创建计时事件。“平时用得少”“生成 2K”本身不构成排除或开启指令。用户仅关心某个局部模块时只挂该模块相关探针。
4. 将用户意图、部署配置和本次执行事实分别保存。进入再生成分支时使用独立 `phase=regen`，即使复用同一 DiT/VAE 实例也分开归属。确认绕过记 `skipped`；已执行但用户排除记 `executed / excluded`；缺少执行证据记 `unknown`；请求纳入但缺计时记 `unavailable`；中途异常记 `failed` 并保留局部区间。**计时策略绝不写回生成开关**。排除单段时，完整请求的端到端计时仍覆盖用户实际等待的全部阶段。

## 执行与交付

| 模式 | 选择依据 | 范围 |
|---|---|---|
| basic（默认） | 总耗时、阶段占比、常规对比 | 请求到文件可用、各阶段 wall time、可取得的资源摘要 |
| detailed | 哪个去噪步慢、DiT/VAE 内部哪里慢 | 增加 step、forward、Block、算子组、VAE chunk/batch |
| deep | kernel、带宽、通信或流水线空洞 | 在指定 pass 和代表性 step 上增加 profiler trace，记录采样窗口 |

按 [测量与接入说明](references/measurement.md) 绑定真实调用边界。脚本 [profile_h3.py](scripts/profile_h3.py) 可单独生成选点计划，也可在部署适配层导入 Recorder。执行生成、重试或 A/B 测量时沿用原有请求与生成配置。已经有 trace 时直接分析，保留原数据。

记录本次的后端、请求完成边界和可观测范围。只有客户端访问权限时，报告端到端等待和有证据的指标。能查看 worker 时再核对设备、rank 和并行配置，两个单卡副本分别报告。

阶段日志无法细分时，在基础报告标明缺测。deep 优先复用同请求、同 rank 的 trace，按测量说明中的“Deep 数据复核”判断去噪窗口、CPU 模块和 GPU 活动的覆盖范围。将结果写入独立的 report-deep.html，标明直接测量、离线归属和缺测项。

选详细版时，在正式采样前核对服务侧能否输出 step、forward、Block 的起止和编号。若只能读阶段日志，先接入同请求的模块计时或已有 trace，再验证短样本确有明细。无法接入时说明本次只能交付阶段级结果。离线复盘先按请求 ID 核对 run.json、API 响应、输出视频及 trace；其他请求的深度记录单独出报告。

Harness 有 `deep/forward_data.json` 时，执行 `python scripts/report.py deep/forward_data.json deep/report-deep-revised.pdf --mode full --stage-run path/to/run.json`。第一节先展示阶段请求 ID、配置和简版七项指标（结果、单位、有效样本、口径），再列深度采样来源和窗口。优先传同一次请求的 run.json；用户指定的基准请求可以单独标明来源后并列展示。没有可关联的请求记录时保留七行并标明覆盖率。第二、三节从深度输入读取实际 forward 与 Block。GPU 探针转换结果使用 CUDA Event 列，FinalLayer 单列；CPU trace 使用 CPU 模块区间。真实步号来自 step_index。

qyb 当前已核实的 H3 服务在 `runtime/managers/gpu_worker.py` 将峰值保留字节数除以 `1024**2` 返回 peak_memory_mb。对该版本采集时写入 `metadata.api_peak_memory_unit="MiB"`，回放旧记录传 `--peak-memory-unit MiB`。其他部署按各自实现确认。运行环境没有 ffprobe 时，脚本会尝试直接读取普通 MP4 的视频轨样本表。

用户要求细化 DiT 去噪时，先检查已有深度记录各 Block 的 `attention_ms / mlp_ms / adaln_ms / norm_ms`。有数据时第二节按 forward 汇总，第三节给出每个 Block 的分项及总耗时。分别标出采样循环、DiT forward 和 Block 的边界。若需要解开某一步的准备、引导或 latent 更新，在部署实际执行的调用处采集独立区间，保存 pass、step、forward、rank 和计时来源。不同请求的阶段值分别列示；仅有包含时间时保留模块嵌套关系。

导出前核对七项指标的证据。历史 Harness 记录可直接读取 metadata.response.peak_memory_mb，并从 metadata.output.path 指向的 MP4 核实帧数。视频迁移后给 report.py 传 `--media-root 视频目录`。简版只剩首帧缺测且接口仅返回成片时，在报告中注明观测限制；有逐帧输出时在首个可读输出帧回调调用 `rec.mark_first_frame()`。导出后逐项检查有效样本数，先补读已有证据，再报告真正缺测的项目。

输出一份可核查的原始记录和一份面向用户的报告。附带的 [report.py](scripts/report.py) 可把 Recorder JSON 转为离线 HTML。优先回答用户的问题，列出实测值、未覆盖项、证据所指的瓶颈以及可验证的下一项优化。两次或多次运行的比较口径见测量说明。

每次测评结束，自动执行 `python scripts/report.py run.json report.html --mode simple` 或 `--mode full`。在原始 JSON 同批目录交付同名 PDF；deep 使用 report-deep.html / report-deep.pdf。确认 PDF 可打开且包含“阶段明细”“逐步去噪”“Transformer Block 明细”后交付。简版只在第一节显示七项指标，后两节各用一句话说明范围；详细版 PDF 展示三节明细，完整证据保留在 JSON 和 HTML。报告环境需要 PyMuPDF；开始测评前确认可用，在独立报告环境安装即可。导出失败时用原 JSON 重试，避免重复推理。
