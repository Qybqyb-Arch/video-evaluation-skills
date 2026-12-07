# 从任务清单到结果

下列示例中，`PY` 代表规划用 Python，`EVAL_PY` 是评分用解释器，`S` 为技能目录，`R` 为官方仓库，`W` 为一次运行的工作目录，`IMG` 为与生成比例对应的图片目录。智能体用实测路径构造参数列表，按所在系统执行。各命令可在不同机器上运行。

## 1. 生成任务清单

“所有维度，每维 20 条”选每维 20 个不同的图文配对，每对默认生成 5 次，得到每维 100 条视频。共享维度按主体和背景轮流选对。十维合起来是 60 对、300 个不同视频。若用户指定每对 2 次，仍选相同的 20 对，每维 40 条。

```text
PY S/scripts/make_tasks.py --root W --ratio 16-9 --per-dim 20 --dry-run
PY S/scripts/make_tasks.py --root W --ratio 16-9 --per-dim 20
```

用 `--videos-per-prompt K` 覆盖默认 5；`--dimensions` 限定维度。`--full` 选择全部 1118 对，K=5 时是 5590 条。只有明确指定视频总预算或按组取样时才使用旧兼容参数 `--videos-per-dimension` 或 `--pairs-per-family`。只有官方配对和五次采样均完整时才使用榜单公式。

## 2. 绑定参考图、模型与输出

官方图文配对可直接执行以下命令。第一次核对输入时会自动下载官方裁剪图包并解出本计划用到的图片。其他模型的生成器可以从第二条命令的标准输出取得本次 `IMG` 路径，两条命令共用同一份缓存。

```text
PY S/scripts/check_inputs.py --tasks W/tasks_i2v.json --record W/images.json --decode
PY S/scripts/prepare_images.py --tasks W/tasks_i2v.json
```

对每条任务，把 `IMG/image_name` 作为首帧图像条件，将 `prompt` 原文传入模型；支持种子时使用 `seed`。将输出保存为 `W/videos/<output_name>`。已有同版官方图片或已传到另一台执行机时，可显式传 `--image-root IMG` 直接读盘。缓存位置、断点恢复和其他比例见[环境说明](environment.md)。模型接口若要求上传，记录源图哈希与服务返回的文件 ID。记录模型版本、采样设置、分辨率、帧率、时长、请求 ID 和文件对应关系；任务索引用于区分独立生成的样本。需要断点恢复时先核对已有输出和服务作业状态。若服务在提交后中断、结果状态不明，先查询该次请求。

使用 H3 兼容 API 的示例（其他生成器直接使用自己的 I2V 接口）：

```text
PY S/scripts/generate_h3.py --plan W/tasks_i2v.json --reference W/images.json --image-root IMG --videos-dir W/videos --endpoint ENDPOINT --model MODEL --uri-map W/image-uris.json
```

`ENDPOINT` 为所选服务的完整 `/v1/videos` 地址。`image-uris.json` 把每个图片文件名映射到服务端可读取的同一张图；服务支持数据 URI 时可改用 `--inline-images`。可用 `--payload` 传该服务要求的生成参数，令牌经 `VBENCH_I2V_GEN_TOKEN` 传入。脚本使用 `fl2va`、首帧索引 0 和清单种子，按作业 ID 轮询并下载视频。同一输出目录使用单个生成进程。

已有视频按来源清单关联官方图、提示词及样本序号。原文件名不同可依据来源映射准备一份以 `output_name` 命名的评分输入；相同视频在多个维度只保留一份。若缺少生成时的图片指纹，用原始生成记录核实实际输入后建立指纹，并标明核实依据。无法确认的图像配对标为待核实。自定义图片或提示词走上游 README 的 `evaluate_i2v.py --mode custom_input --custom_image_folder ...` 流程，按自定义输入单独汇报。

## 3. 验收与小样实跑

```text
PY S/scripts/check_inputs.py --tasks W/tasks_i2v.json --image-root IMG --reference W/images.json --videos-path W/videos --decode
```

检查输出能解码、含足够的有效帧、尺寸和时长符合生成配置。镜头运动按提示词对应类别判定，保留官方文件名。为每个目标维度从正式清单取一条完整任务，保留图、提示词、序号和实际 seed，将这些任务写入单独的小样清单并为其建立指纹记录。小样使用单独结果目录。先用下一步命令跑通真实 scorer，再启动批量。若是新模型，先生成这些小样再放行余下队列，可减少成本。

## 4. 执行每个维度

从清单读取维度列表，每个维度用独立进程执行一次。例：

```text
EVAL_PY S/scripts/run_dim.py --repo R --tasks W/tasks_i2v.json --image-root IMG --reference W/images.json --videos-path W/videos --results-root W/results --dimension i2v_subject --device DEVICE
```

`DEVICE` 是小样通过的 PyTorch 设备。可加 `--cache-dir CACHE`，预置权重时按环境选择 `--local`。加 `--dry-run` 仅检查文件映射。实际运行将每个维度的图文配对写入 `results/<维度>/inputs.json`，调用对应官方 `compute_<维度>`，核对逐条输出后写入 `results.json`。输入路径以评分机为准。已完成的结果可先汇总检查，只补跑失败维度。改变模型、视频、评分器版本或权重时使用新的结果目录。

## 5. 汇总与交付

```text
PY S/scripts/aggregate.py --tasks W/tasks_i2v.json --results-root W/results --repo R --out W/scores.json --report W/report.md
```

汇总检查计划指纹、逐维视频名单、重复项、条件图对应关系及分值是否有效。失败或漏评会写入 JSON，进程返回非零；补齐后重跑。镜头运动的未覆盖类别显示为空。分别报告唯一视频数、每维实际评分数、原始分和采样口径。全量九维覆盖通过校验时，用所选仓库的 `scripts/cal_i2v_final_score.py` 生成质量分、条件分和总分；十维交付另检查闪烁维度是否完成。保留原始结果与复现所需的模型、数据和环境记录。

## 生成独立 PDF

报告随本批工作目录交付。报告解释器需要 PyMuPDF 1.24 或更新版本（例如使用该解释器执行 `-m pip install "PyMuPDF>=1.24"`）。可设置 BENCH_REPORT_PYTHON 为已安装 PyMuPDF 的报告解释器路径，评分环境会用它渲染。也可在该轻量环境读取保存的结果并重建 PDF。报告使用随技能携带、标明来源的榜单快照。逐维名次是插入快照后的数值参照。抽样、部分覆盖和自定义采样在报告中分别注明。

在输出目录准备可选的 `report_context.json`，也可将 `BENCH_REPORT_CONTEXT` 指向该文件。根据真实运行记录填写 `model`、`version`、`date`、`generation_hardware`、`scoring_hardware`、`generation_settings` 和 `scorer_version`。未记录的项目留空。报告首页显示本次配置，后续页面列出实测分、覆盖数、各项榜首、官方中位数、参考名次和雷达图。雷达图同时绘制本次实测、官方中位数和快照总分榜首模型。

`aggregate.py` 在 `--out` 指定的分数 JSON 旁生成同名 PDF，把本次模型名称传给 `--model`。补做报告只需执行：

```text
python SKILL/scripts/finish_report.py --scores WORK/scores.json --model MODEL --out WORK/VBench-I2V_report.pdf
```

官方 I2V 榜涵盖九项。闪烁维度保留实测值，对比表注明无榜单列，雷达图上相应的官方序列留空。
