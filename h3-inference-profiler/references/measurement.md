# 测量与接入说明

## 取得分派证据

在服务入口和实际 worker 之间传递相同 request ID。对齐归一化后的 Base 请求、分派结果、配置来源、运行时分支和 pass 序号。Ref2VA 的参考视频自带音轨时，由解码器是否取用音轨决定音频探针。分清参考音频编码和最终生成音频的解码。对不带角色的通用 image 字段，先读部署的参数映射。

Diffusers 的 MiniMaxH3Blocks 将 image、last_image 用作首尾帧，将 references 用作通用参考。可以对完整 Base 参数调用 diffusers_roles(kwargs)。SGLang 在 MiniMaxH3Pipeline 中注册编码、latent、timestep、denoising、decoding stage；在本地查找实际 stage 实现及其条件判断，不能从 stage 已注册推断它做过计算。自定义高分辨率分支可能位于服务编排层、另一 worker 或独立任务。查明分派、子请求关联和完成回调。跨进程用 trace/request ID 关联，不能直接相减两个进程或机器的本地时间戳。

来源：[MiniMax H3 任务与再生成说明](https://github.com/MiniMax-AI/MiniMax-H3)、[Diffusers 条件分派](https://github.com/huggingface/diffusers/blob/main/src/diffusers/modular_pipelines/minimax_h3/modular_blocks_minimax_h3.py)、[DiT 实现](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_minimax_h3.py)、[SGLang 流水线](https://github.com/sgl-project/sglang/blob/main/python/sglang/multimodal_gen/runtime/pipelines/minimax_h3_pipeline.py)。记录实际使用的版本和 commit。评测用例组织参考 [Anthropic skill-creator](https://github.com/anthropics/skills/blob/main/skills/skill-creator/SKILL.md)。

## 运行工具

在 Skill 目录执行。保存以下规范化输入为 request.json，可直接得到选点计划。roles 是已经确认完整的外部条件清单；[] 表示纯文本，null 表示未知。runtime_task 只接受已验证的 Base 分派结果。仅分析再生成时加入 `"focus":"regen","regen_policy":"include"`，记录器仅保留请求总时间及再生成分支的探针。默认 focus 为 request。脚本不会加载模型。

```json
{"roles":["last_frame"],"runtime_task":null,"detail":"detailed","regen_policy":"auto"}
```

```sh
python scripts/profile_h3.py request.json
python scripts/report.py run.json report.html
python scripts/compare.py --baseline a1.json a2.json --candidate b1.json b2.json --vary precision
```

接入时把 scripts 目录加入适配层的模块搜索路径。下面给出同步服务的调用位置，函数名代表部署已有逻辑。异步调用应包住已有的 await、future 完成或回调。每个并发请求和每个 rank 使用独立 Recorder。跨线程回调显式传递 request、phase 和父 span 上下文。分布式再生成须在调度端和 worker 分别设定策略，确保排除策略也传给远端。

```python
from profile_h3 import Recorder, diffusers_roles

rec = Recorder({"roles": diffusers_roles(base_kwargs), "detail": "detailed",
                "regen_policy": user_policy}, metadata={"request_id": request_id})
with rec.span("end_to_end"):
    with rec.span("generation_latency"):
        with rec.span("base_generation"):
            base = existing_base_call(**base_kwargs)
        if existing_regen_decision:                 # 使用服务本次原有决策
            with rec.regeneration():
                output = existing_regen_call(base)
        else:
            rec.regen_skipped()
            output = base
    with rec.span("export"):
        existing_export_and_wait(output)
run = rec.result()                                  # 在测量区间外统一取 CUDA Event
```

在外层异常处理或 finally 中保留失败记录，保留原异常。若根计时只能从 worker 开始，请命名为 service_processing，并注明端到端不可得。只看基础阶段时直接报告 base_generation，不从端到端减去推测的再生成时间。只测高清时保留分支入口和再生成内部探针，完整链路数据按需采集。

示例内部边界：用 rec.span("denoise_step", level=3, step_index=i, video_sigma=..., audio_sigma=...) 包住现有步骤；内部用 rec.span("transformer_forward", level=3, stream=current_stream, step_index=i) 包住实际 forward。为 Block 及子节点附 step_index、block_id、forward_id 和 rank，跨 pass 的 step 编号可以从零重新开始。传入元数据前转成可序列化值，避免在热循环里用 GPU tensor.item() 触发同步。

## 指标与计时口径

| 范围 | 采集内容 |
|---|---|
| 请求与冷启动 | 请求接收、排队、校验、加载、预热、编译、Context-IR（若执行）。分别给出冷启动、热生成、服务处理和到文件可用的 wall time。generation_latency 从输入准备到本次最后一次音视频 latent 解码结束。 |
| 条件与 latent | 分模态记录媒体加载、重采样、编码、打包、传输；记录视频、音频、文本、参考与总 token 数和 latent shape。模态子计数注明是否互斥。 |
| 采样与去噪 | 视频和音频 scheduler 设置；每个 pass 的 denoising 总区间，detailed 增加每步 wall、DiT 与 scheduler 流上时间、两个 sigma、活跃 token、缓存命中、可得的显存峰值。 |
| DiT | 给每个 Block 编号；采集 AdaLN、Norm、QKV、QK Norm、RoPE、Attention kernel、输出投影、MLP、Residual/Gate。使用 block、attention、mlp、norm 等名称及 attrs。融合且不可拆分时只报告融合组，逻辑子项标 fused。 |
| 解码与导出 | 视频和音频 VAE 分开。记录 chunk、tile、decoder forward batch、拼接、offload、D2H、编码、音视频封装和写盘。批量 forward 只计一次。 |
| 高清再生成 | 记录进入/绕过依据、基础和目标分辨率、再生成步数、条件准备、实际执行的去噪、解码与跨 worker 传输。复用条件、缓存或音频时只记录实际工作；导出移到哪个 pass 由源码确定。 |
| 资源（贯穿阶段） | 按 GPU/rank 记录分配、保留、峰值、GPU/CPU 利用率和功耗。deep 用选定 step 的 torch.profiler/Chrome trace 或 Nsight Systems 查传输、通信、kernel 数与重叠；单 kernel 的 SM/HBM 指标按需用 Nsight Compute。注明采样频率、设备与数据来源。 |

wall 用 perf_counter_ns。GPU 时间用目标 device/stream 上的 CUDA Event；脚本于 result() 统一读取。多 stream 不可从一对事件推导总工作量，使用 trace。不要逐步全卡同步。显存分配器、保留量和整卡显存分别报告；并发服务共享的峰值不能归到单个请求。记录无法隔离的原因，不重置其他请求共用的峰值计数器。

在可用 CUDA 的 PyTorch 部署中，deep 可以把下面的上下文放在选定 pass 的一个实际迭代上。每个 rank、pass、step 使用独立文件名。文件导出在已结束的请求计时区间外完成。该运行单独标为 deep，记录 profiler 的采集开销。

```python
from contextlib import nullcontext
from torch.profiler import ProfilerActivity, profile

# 位于原有去噪循环内；selected_steps 是调用者选定的采样窗口。
capture = (detail == "deep" and current_pass == selected_pass and i in selected_steps
           and (current_pass != "regen" or user_policy != "exclude"))
probe = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=True, profile_memory=True) if capture else nullcontext()
with probe:
    result = existing_denoise_step(...)  # 原有迭代，只执行一次
if capture:
    pending_traces.append((trace_path, probe))
# 请求完成后：对 pending_traces 的每个 (path, p) 调用 p.export_chrome_trace(str(path))。
```

## 报告与比较

### 简版七项指标

每条记录对应一个请求的 client/coordinator 视角，保留唯一成功的 end_to_end。简版合并多次重复时，把同条件、同测量窗口的记录保存为一个 JSON 数组；只提交每个请求的一份记录。阶段跨 pass 合并时对同一时钟上的外层区间取并集。高清按请求意图排除而实际执行时，缺少完整区间的请求级去噪和解码值标为缺测。

| 指标 | 适配层取值与计算 |
|---|---|
| 端到端推理时延 | end_to_end.wall_ms / 1000，截止到最终产物可用。 |
| 视频生成速度 | metadata.output_frames 用输出文件核对，除以本请求端到端秒数，再跨请求取均值。 |
| 峰值 GPU 显存 | metadata.api_peak_gpu_gb 取服务 API 的单请求峰值，按 API 文档将 B、MB 或 MiB 换算为十进制 GB；在记录中注明原单位及多卡口径。 |
| 观测并发 | metadata.observed_concurrency 取同一客户端或服务观测窗口内同时在途请求的最大数，可用到达/结束事件扫描；相同时间先处理结束。跨样本取最大值。 |
| 首帧生成时延 | metadata.first_frame_latency_s 从请求开始到首个可用帧的回调或服务事件，以同一时基测量。只有整段视频下载时留空。 |
| 去噪计算时延 | denoising 外层 wall 区间，单位秒。包含异步提交或等待，以阶段时延解读。 |
| VAE 解码时延 | 解码父区间 vae_decode 或经源码确认的合并 decoding；亦可取视频与音频两路完整解码区间的并集。不完整的拆分记录留空。 |

除并发外，对每项有效请求等权平均，同时报告有效样本数 / 总数。缺失的 API 指标或首帧事件使用 null。首次使用可在报告机执行 `python -m pip install pymupdf`，无需给推理容器增加依赖。

Harness 旧记录保留原始 JSON。报告导出时优先读已规范化的指标；帧数缺失则用 ffprobe 读取实际视频流的 nb_frames，必要时逐帧计数。视频迁移后保持同名，保留文件大小进行匹配。API 字段 peak_memory_mb 默认按标称 MB 换算为 GB；部署若已确认字段使用 MiB，则在 metadata.api_peak_memory_unit 指定 MiB。报告保留 API 原值及换算口径。

客户端并发只对所列请求给数。存在客户端端到端边界、唯一请求 ID 和墙钟锚点时，对实际在途区间扫描。多请求还需共同的 metadata.batch_id 和 metadata.clock.domain。controls.concurrency 仅是配置。首帧打点须与端到端计时共用时钟和可见边界。服务端解码出的第一帧与客户端可读首帧应分别标注；整段文件时长和视频播放帧率都不能推得首帧时延。

### Deep 数据复核

1. **时间与请求边界。** 以请求 ID、输出路径、worker/rank 对齐日志。输出路径可能先于 pipeline 启动打印，要按本版本日志的顺序找开始与结束，并排除交错的其他请求。保存客户端单调时钟与墙钟锚点、服务时钟来源和转换方式，偏移只应用一次。未校准的跨机区间分栏展示。服务总区间减去已覆盖阶段并集所得的空档标为未归属；精确排队时间需要队列两端的事件。
2. **覆盖计数。** 对 Base 可在 plan 请求中给 sampling_steps。只有已核实该版本将 N 个 sigma 点转换为 N−1 个区间且每区间调用一次 DiT 时才传 forward_rule="sigma_intervals"。expected_forwards 是调度预期。将独立运行证据支持的总次数写入 metadata.dit_forwards，逐个识别的完整采样窗口内 forward 数写入 metadata.profiled_forwards；不能确认时留空。再生成 pass 独立统计。记录 profiler warmup 以及有效采样区间。ProfilerStep 是采集窗口，依据 DiTModel 或 VAE 父模块识别去噪与解码；只有存在真实 step_index 时才绘制逐步曲线。
3. **模块归属与分母。** 标明 CPU 事件 ts/dur 的来源以及 inclusive 口径。显式模块或 range 可提供身份；依靠同一进程、同一线程、同一 forward 内的最内层包含区间归属时，标为离线推断，有歧义则留空。报告 Attention 等占比时给出分子、分母、时间域和覆盖范围，按区间并集去重，列出未归属部分。对异常短的 Block 复核真实 block ID 或调用顺序、缓存 warmup、命中分支及同类算子调用数；单凭 CPU 时长无法证明跳算或 GPU 加速。
4. **GPU 活动。** 分别盘点 kernel、传输、设备/流和 CPU→GPU 关联证据。CUDA Event 只能支持对应流区间的读数；流间重叠需要 GPU 时间线。采集失败时将错误原文与缺测原因放在 metadata.unavailable。按 rank 和 pass 报告，保持 GPU kernel、timeline 及重叠项的缺测标识。单独核对 Activity 采集与硬件性能计数器所需条件，检查实际库加载、活动配置、驱动日志与设备 minor 映射。把权限归因标为待验证假设，不能由单个 CUPTI 初始化错误断定需要提权。
5. **采集开销。** 普通与 profile 请求分别留档，在同配置、同口径下报告两次值、差值、倍率、样本数以及缓存冷热和运行顺序。单对观测仅说明本次差异。沿用已有 trace 做修订时，只更新独立的 deep 产物。

将 rec.result() 用 UTF-8 JSON 保存到每次运行独立目录。原始 spans 包含父 ID、pass、本进程相对时间、wall_ms、gpu_ms、状态与属性。用 metadata 保存硬件指标、不可得或融合的指标及原因、部署配置和证据位置；deep 同时保存 trace 及采样窗口。资源或 trace 可用时随报告交付。未发生或缺失均不用 0 代替。

CUDA Event 建立、记录或读取失败时，查看该 span 的 gpu_error。wall 区间独立保留，GPU 时间留空。设备异步报错时还要核对推理服务记录的请求完成状态和输出有效性。按精度、后端等因素比较时，工具会核对两个请求的媒体角色序列。

HTML 给出阶段表、逐步曲线与 Block 明细。结论须点明计时口径、样本数与覆盖率。若给出阶段或算子占比，只用同一时钟、相同设备和互斥区间。父节点 exclusive wall = 父区间长度减去直属子区间在父范围内的并集长度。并行 kernel 的时间占比改用 trace 时间线；不能把跨 rank、跨 stream 或父子 inclusive 值相加。用 parent、phase 和 block_id 回查原始数据。

在 metadata.controls 填齐用于匹配的字段：模型与框架版本、commit、硬件/驱动、输入及参考顺序的标识、seed、帧数、尺寸、步数、采样器、精度、量化、缓存、attention 后端、并行方式、rank、冷/热状态与并发度。每组重复热测。compare.py 校验提供的控制项、任务、模式和再生成执行状态，用 --vary 指定唯一变化因素（如 precision 或 regeneration）。工具只能校验已填写字段。各 rank 单独对比；对端到端选服务入口的一份记录。每组输出均值、中位数、最近秩 P95、总体标准差、样本数和中位数差；只有一次实测时报告单次结果，避免解读尾延迟。输入不匹配时展示两份独立结果并列出差异。

对同配置、同 seed 的原始输出与插桩输出核对帧数、音轨、张量形状和内容；确定性路径比较哈希，非确定性路径用事先确定的数值容差。用部署外部的同一计时器分别测开启/关闭采集的热请求，报告开销百分比。对量化等主动改变数值的实验，另外报告输出一致性或质量指标。

## 验收用例

用真实请求重放“只生成一段视频”和“查这段 H3 推理为什么慢”来核验 Skill 的触发边界。用纯文本、仅首帧、仅尾帧、双端点、参考图和音视频混合参考核验分派。对每种任务覆盖再生成执行/绕过，以及用户纳入/排除；重点检查排除时复用的 DiT 没有泄漏到 Base 明细。缺少分派证据、融合算子、再生成失败和多 rank trace 要能保留不完整性。把真实误触发、误分派、缺测和重复计数样本加入回归，记录通过数与总数。
