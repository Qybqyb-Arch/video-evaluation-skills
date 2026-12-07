# 跨后端采集

在 skill 目录运行。每次用新的输出目录。成功后得到 `output.mp4` 和原格式的 `run.json`。采集只用 Python 标准库，导出 PDF 的环境需要 PyMuPDF。

## HTTP 接口直接返回 MP4

```sh
python scripts/measure_portable.py --backend my-h3-api --out-dir runs/http-01 --url http://127.0.0.1:8000/generate --payload request.json
python scripts/report.py runs/http-01/run.json runs/http-01/report.pdf --mode simple
```

将地址和 JSON 换成部署原有的生成接口和请求体。该入口发一次 POST，读取 HTTP 200 的 MP4 到文件关闭，支持 video/mp4 和 application/octet-stream。首个 HTTP 字节不能证明首帧可读。收到任务 ID、JSON 地址或流式事件时，使用下面的客户端入口完成取片流程。需要鉴权、上传文件或使用 SDK 时也可复用自己的客户端。

## 通过已有客户端或推理命令测量

```sh
python scripts/measure_portable.py --backend my-h3-service --out-dir runs/client-01 --command python my_client.py --request request.json --output "{output}"
```

`my_client.py` 代表部署中已经能完成推理的程序，其参数沿用原接口。把成片路径写成独立参数 `"{output}"`，工具会替换为本次的新 MP4 路径。`--command` 放在最后，程序须等到本次成片写完才退出，失败时返回非零。该时延包括客户端启动、等待和下载或导出。若命令每次都会加载模型，结果包含冷启动。要测常驻热模型，可在进程内使用下一节的入口。

前两种方式默认只观测客户端。去噪、VAE、GPU 显存、高清分支和首帧回调等指标需由同一请求的内部证据补充。CLI 为每次运行生成本地 ID，同步 HTTP 返回 X-Request-ID 时另存服务 ID 为 request_id，保留 client_run_id。匹配跨进程记录时采用服务或调用方确认的同一请求标识。

任务角色已核实时，可给上述命令加 `--plan plan.json`（放在 `--command` 之前）。例如纯文本任务可用 `{"roles": [], "report_mode": "simple"}`；未知时省略 roles。plan 仅影响计时和报告，HTTP payload 或原客户端决定发送什么。

## 在 Python 进程内采阶段与模块

把本包 `scripts` 加入部署的模块搜索路径。在持有完整请求和导出边界的调用方使用 `capture`。下例的函数对应部署已有的单请求代码。保留其原顺序和参数，并让导出函数写到本次指定的路径。

```python
from measure_portable import capture

plan = {"roles": [], "report_mode": "full", "detail": "detailed"}
with capture("runs/local-01", backend="local-python", plan=plan,
             boundary="热模型输入准备至音视频成片落盘") as (rec, output):
    with rec.span("input_preparation"):
        inputs = prepare_inputs(request)
    with rec.span("denoising"):
        latent = denoise(inputs)
    with rec.span("vae_decode"):
        media = decode_audio_and_video(latent)
    rec.regen_skipped()  # 仅在这个请求已确认绕过高清分支时调用
    with rec.span("export"):
        export_mp4(media, output)
```

Diffusers 部署可用 `profile_h3.diffusers_roles(resolved_inputs)` 从实际解析后的完整 Base 输入取角色。若只暴露整条 pipeline 调用，先包住该调用；能访问实际 stage、step 或 Block 时，再加入计时点。异步任务在计时区间内 await 完成。阶段可以使用 `rec.span("denoise_step", level=3, step_index=i)`，模块可以使用 `rec.span("block", level=3, block_id=j, step_index=i, forward_id=f, stream=actual_stream)`。stream 取自执行该调用的 PyTorch CUDA 流；省略时只记录主机经过时间。有首帧可读事件时调用 `rec.mark_first_frame()`。

单独的远端 worker 只能观测服务内部阶段时，用[通用 Recorder](measurement.md)记录 service_processing，并与客户端按请求 ID 关联。在线取不到内部计时的项目保留缺测。失败请求保留带 failed 状态的区间和 run.json，下一次采集使用新目录。

详细报告导出命令为 `python scripts/report.py runs/local-01/run.json runs/local-01/report.pdf --mode full`。HTML 同时生成。已有 Recorder 记录直接走这一步。
