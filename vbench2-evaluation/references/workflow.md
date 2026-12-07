# 从任务到报告

示例使用 Python 参数表示调用方式。将 SKILL、WORK、REPO、CACHE、EVAL_PYTHON、MODEL 和 COMMIT 替换为实际值；路径带空格时作为一个参数传递。REPO 指向官方仓库里的 `VBench-2.0` 子目录。WORK 对应本次模型和配置，跨主机时以执行端能访问的路径为准。

## 生成计划

```text
python "SKILL/scripts/make_tasks.py" --root "WORK" --per-dim 8 --config model-a
python "SKILL/scripts/auto_eval.py" --workdir "WORK" --dry-run
```

第一条生成 `WORK/vbench2_eval/scope.json`，其中 `task_file` 是生成任务，`meta_file` 是官方评分用的筛选元数据。第二条即使没有评分环境，也能列出每维已有和预期视频数。把 `--per-dim 8` 换成 `--full` 可计划全量；追加 `--dimensions Camera_Motion Diversity` 可限定维度。每维上限是该维实际收录的提示词数。改变范围时选新目录。

默认按官方规格采样，普通维度每个提示词生成 3 次，Diversity 每个提示词生成 20 次。仅在用户明确要求自定义次数时使用 `--videos-per-prompt K`。

| 18 维提示词范围 | 提示词条目 | 计划视频 |
|---|---:|---:|
| 每维前 8 个 | 144 | 568 |
| 每维前 20 个，Diversity 取全部 10 个 | 350 | 1,220 |
| 完整官方元数据 | 1,230 | 3,860 |

## 生成或导入

读取任务的 `prompt`、`seed`、`video_name`，写入 `WORK/vbench2_eval/<scope.videos_dir>/<video_name>`。`video_name` 已含维度目录，保留清单给出的标点、原文前 180 个字符和从 0 开始的编号。同一提示词的不同编号对应独立生成。生成器不支持显式种子时记录该限制和服务返回的任务 ID。时长、分辨率、步数按用户和实际模型确定。辅助问题留在评分元数据里。

- **已有文件**：按来源清单核对模型、提示词和编号。复制、链接或映射到同一布局；保留原文件。逐条检查视频轨可解码且非空，检查时长、分辨率是否符合本次请求。把日志、清单、临时文件放在维度视频目录之外。
- **其他生成器**：调用该模型公开的推理函数、CLI 或已授权的 API，将输出写到上述目标。记录请求与产物映射。失败时根据清单只补缺失文件，先确认已提交的远程作业状态。
- **H3 兼容服务**：可用以下适配器。它依赖创建任务、按 ID 查询、下载 `/content` 这三个接口。端点和模型由当前使用者提供。服务需要额外参数时，复制 `assets/tasks_template.json`，填写实际 `payload_template`，创建计划时传 `--template`。同一个运行目录同时使用一个生成进程。

```text
python "SKILL/scripts/gen_worker.py" --tasks "TASK_FILE" --dry-run
python "SKILL/scripts/gen_worker.py" --tasks "TASK_FILE" --endpoint "SERVICE_URL" --model "MODEL"
python "SKILL/scripts/gen_worker.py" --tasks "TASK_FILE" --status
```

## 官方评分

用评分端 Python、所选源码和权重，在独立工作区先运行代表性提示词组。复用已生成的同一组视频即可。烟测通过的证据是原始 `*_eval_results.json` 含请求的维度、有限数值和匹配的逐项记录，且本次 `*_full_info.json` 指向实际输入。再运行正式批次。

```text
python "SKILL/scripts/auto_eval.py" --workdir "WORK" --python "EVAL_PYTHON" --repo "REPO" --cache-dir "CACHE" --model "MODEL" --source-commit "COMMIT"
```

按维运行的等价入口如下。标准模式须传本次筛选元数据；输入路径直接指向含 MP4 的单维目录。`--dry-run` 可显示传给上游的参数。重跑时核对视频、权重、提交及参数仍属同一次实验，任何一项变化都另建结果目录。

```text
python "SKILL/scripts/run_dim.py" --root "WORK" --python "EVAL_PYTHON" --repo "REPO" --cache-dir "CACHE" --dim Camera_Motion --videos-path "DIM_VIDEOS" --output-path "DIM_RESULTS" --meta "META_FILE"
```

只有任意自有视频且无法匹配官方提示词时，使用 `run_dim.py --mode custom_input` 并一次指定一维。当前上游支持 Human_Anatomy、Human_Identity、Human_Clothes、Diversity、Multi-View_Consistency。仍传入视频目录；Diversity 需要同一提示词的 `prompt-0.mp4` 至 `prompt-19.mp4`。其余 13 维依赖官方元数据。自定义实验单独列出官方输出、输入数、有效数、无效数和逐维分，不走标准样本汇总器。

## 汇总与交付

批量评分会自动汇总；已有逐维官方结果时，直接执行下面两条。将 SCORES_JSON 换成汇总文件实际位置。若原始结果放在别处，用 `--results-root` 指向含逐维子目录的结果根，配合本次 `--meta`。每维选最近的原始结果，Diversity 还需要同一批的 `*_full_info.json`。同目录的历史结果应属于同一次实验。

```text
python "SKILL/scripts/aggregate.py" --root "WORK" --model "MODEL" --source-commit "COMMIT" --out "SCORES_JSON"
python "SKILL/scripts/build_report.py" --scores "SCORES_JSON" --out "REPORT.md"
python "SKILL/scripts/diagnose_invalid.py" --results-root "RESULTS_ROOT"
```

汇总器对缺少或重复的样本、错误的维度名、非有限分数和缺少输入组的 Diversity 返回非零退出码，并保留诊断 JSON。报告中列出实际得分项和覆盖率，保留官方无效记录；补跑的诊断实验另列。完整标准口径先计算每个能力类别内的维度均值，再对五类等权平均。需要复核时，将本次核验通过的 18 个原始结果按维度分目录打包，在空目录调用上游 `scripts/cal_final_score.py --zip_file <zip> --model_name <name>`。

## 生成独立 PDF

报告随本批工作目录交付。报告解释器需要 PyMuPDF 1.24 或更新版本（例如使用该解释器执行 `-m pip install "PyMuPDF>=1.24"`）。可设置 BENCH_REPORT_PYTHON 为已安装 PyMuPDF 的报告解释器路径，评分环境会用它渲染。也可在该轻量环境读取保存的结果并重建 PDF。报告使用随技能携带、标明来源的榜单快照。逐维名次是插入快照后的数值参照。抽样、部分覆盖和自定义采样在报告中分别注明。

在输出目录准备可选的 `report_context.json`，也可将 `BENCH_REPORT_CONTEXT` 指向该文件。根据真实运行记录填写 `model`、`version`、`date`、`generation_hardware`、`scoring_hardware`、`generation_settings` 和 `scorer_version`。未记录的项目留空。报告首页显示本次配置，后续页面列出实测分、覆盖数、各项榜首、官方中位数、参考名次和雷达图。雷达图同时绘制本次实测、官方中位数和快照总分榜首模型。

标准逐维汇总器 `aggregate.py` 在分数 JSON 同目录生成同名 PDF，`auto_eval.py` 批量运行也会触发此步骤。自定义入口 `run_dim.py --mode custom_input` 在该次专用输出目录生成 `VBench2_report.pdf`。已有汇总结果时执行：

```text
python SKILL/scripts/finish_report.py --scores SCORES_JSON --out WORK/VBench2_report.pdf
```
