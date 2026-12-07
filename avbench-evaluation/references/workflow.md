# 执行手册

示例中的 SKILL 是已安装技能目录，WORK 是本批可写工作目录，REPO 是微软 AVGen-Bench 源码目录。用实际路径替换占位符，带空格的路径作为一个参数传递。Python 脚本可从技能目录直接调用，运行数据另存。

## 1. 准备计划

```text
python "SKILL/scripts/make_subset_prompts.py" --work "WORK" --per-category 20
```

“每维 N 条”用 `--per-dim N` 选一批跨类别轮流取样的不同提示词供各项评分共用；“每类 N 条”用 `--per-category N`。每个提示词默认 5 次，显式指定时加 `--videos-per-prompt K`。

输出 `WORK/plan.json` 与 `WORK/prompts_subset20/`。每类按官方顺序取前 N 条，不足时取该类全部。当前 10 类各有 20 条，乐器教程有 35 条。

| 选择 | 计划视频数 |
|---|---:|
| 11 类各 1 个 prompt | 55 |
| 11 类各 20 个 prompt | 1100 |
| 默认全量，或显式 `--per-category 0` | 1175 |

只抽某类时可加 `--categories news sports`。全量提示词目录名为 `prompts/`。随包数据在 `assets/prompts/`，使用其他官方提交时先比对，可用 `--src-dir` 指向该提交的 `prompts/`。已有不同计划时另建工作目录，保留原批次。

## 2. 生成或匹配输入

每条任务以 `prompt` 为生成输入，按主清单的 video 路径写入；K>1 时每轮放在独立的 `VIDEOS/sample-编号/<category>/<原标题>.mp4`。`plan.json` 的 `video` 字段已按官方 `generation/runner.py` 命名。已有文件按来源清单匹配，可复制、链接或直接使用布局相同的视频根目录。原生音视频模型和含音频生成组件的组合系统均可按实际配置记录。模型只产生静音画面时，向用户说明其音频能力或确认要评测的组合系统；静音占位轨会改变实验含义。

- **上游已支持的生成模型**：在 REPO 查看 `batch_generate.py --help`、`generation/runner.py` 和对应 client。按该提交的 provider 参数为每个重复批次分别运行，输出到对应的 sample 目录；使随机状态随重复改变并记录。
- **其他本地或服务端生成器**：读取每条任务，调用该模型实际 SDK、CLI 或服务，按 `video` 保存产物。保留样本、配置、seed（若支持）与请求 ID 的对应关系。
- **H3 兼容接口**：随包适配器接受服务方提供的完整视频任务 URL 和模型标识。需要时通过 `--payload SETTINGS.json` 指定接口支持的生成参数，如 target、步数；seed 取每条任务的值。令牌可由 `AVBENCH_GEN_TOKEN` 提供。适配器记录已返回的任务 ID，中断后用同一配置恢复；同一输出目录一次运行一个生成进程。提交没有返回 ID 时先查询服务记录。

```text
python "SKILL/scripts/generate_h3.py" --plan "WORK/plan.json" --videos-dir "VIDEOS" --endpoint "SERVICE_URL/v1/videos" --model "MODEL"
python "SKILL/scripts/check_inputs.py" --plan "WORK/plan.json" --videos-dir "VIDEOS" --save-json "WORK/input-check.json"
```

输入检查用 ffprobe 读到两种流的实际帧，并逐条核对缺件、额外文件与损坏文件。工具不在 PATH 时传 `--ffprobe`。抽查视听内容、时长、分辨率和同步状况，说明模型自身产生的静音或其他异常。跨主机复制时保留相对路径和批次标识，按需比对文件哈希。

## 3. 环境和官方评分

获取 [microsoft/AVGen-Bench](https://github.com/microsoft/AVGen-Bench)，记录实际提交。按[指标表](metrics.md)查模块目录、环境文件和权重。在对应模块的 Python 中检查依赖导入、解码、实际后端和权重加载。某维在新设备上需要移植时，在同一输入上与参考实现核对结果，再说明可比性。

一次调用一个模块，可为各模块传入不同解释器，`--dry-run` 显示入口、工作目录和参数。运行前完成本批输入检查。下面以视觉质量为例：

```text
python "SKILL/scripts/run_eval.py" --repo "REPO" --python "SCORER_PYTHON" --module q_align --plan "WORK/plan.json" --videos-dir "VIDEOS" --out-dir "RESULTS" --run-tag model-a
```

对其余请求项以对应的 `--module` 和解释器调用。VideoPhy2 可指定 `--videophy-checkpoint`，SyncNet 可指定 `--workers`。每项保存官方原始文件。已有结果先检查批次、源码版本、权重和输入清单，核验通过即可汇总。失败项可在新结果目录或新标签重跑；汇总前把同一批次已核验的各项产物按同一标签组织。若输入已经改变，作为新批次独立评测。

**完整 11 项。K>1 时对每个 sample 目录分别执行官方流程，结果也放在对应子目录，使用每轮相同的官方标题和标签。** 仅在请求涉及其余指标时，检查官方 `run_full_evaluation.sh`、各模块说明、外部服务访问条件以及用户对外部评审的授权。在能运行该官方入口的环境中，可从 REPO 执行：

```text
bash run_full_evaluation.sh --prompts-dir "PROMPTS" --videos-dir "VIDEOS" --output-dir "RESULTS" --run-tag model-a
```

其他环境根据该脚本中每个模块的工作目录、参数和解释器运行同样的 `batch_eval.py`。传本次筛选后的 PROMPTS，Face 使用官方带人脸标注的提示词目录。核对日志中成功、失败及跳过的模块；凭证缺失或部分模块跳过时保留可用分和原因。需要补跑某项时可使用官方 `--only_modules` 参数；聚合是单独的 `aggregate` 步骤。

## 4. 汇总、比较与交付

```text
python "SKILL/scripts/report_metrics.py" --plan "WORK/plan.json" --out-dir "RESULTS" --tag model-a --model "MODEL" --source-commit "COMMIT" --save-json "WORK/scores.json" --report "WORK/report.md"
```

多轮时按轮核验原始结果，再按各轮有效样本或轨迹数加权报告各指标；跨轮汇总标为重复采样实验。默认读取六个本地模块；指定部分时加 `--modules q_align audiobox` 等。输出包含有效数、原始分和权重覆盖率，无有效样本或校验失败时保存诊断并返回非零。四项通用指标核对各类视频数；有逐视频 CSV 时核对文件名。Lip 按通过置信度阈值的轨迹计数，Face 按官方人脸标签与检测规则计数。

核验完整实验时查看官方 `aggregate_score.py --output-dir RESULTS --run-tag model-a --save-json FULL.json` 的每项 source、raw_value、missing_metrics、coverage，并与原始有效样本和模块日志对照。该脚本也会为缺项计算可用权重的均分。全 235 条输入、预期可计分样本和 11 项均经核验，才能使用完整 Total；抽样使用“子集”，缺项使用“部分指标参考分”。对照历史榜单可读 `assets/official_leaderboard_6metrics.json` 中的同名列，并披露样本范围、生成时长、分辨率和模型版本。

## 生成独立 PDF

报告随本批工作目录交付。报告解释器需要 PyMuPDF 1.24 或更新版本（例如使用该解释器执行 `-m pip install "PyMuPDF>=1.24"`）。可设置 BENCH_REPORT_PYTHON 为已安装 PyMuPDF 的报告解释器路径，评分环境会用它渲染。也可在该轻量环境读取保存的结果并重建 PDF。报告使用随技能携带、标明来源的榜单快照。逐维名次是插入快照后的数值参照。抽样、部分覆盖和自定义采样在报告中分别注明。

在输出目录准备可选的 `report_context.json`，也可将 `BENCH_REPORT_CONTEXT` 指向该文件。根据真实运行记录填写 `model`、`version`、`date`、`generation_hardware`、`scoring_hardware`、`generation_settings` 和 `scorer_version`。未记录的项目留空。报告首页显示本次配置，后续页面列出实测分、覆盖数、各项榜首、官方中位数、参考名次和雷达图。雷达图同时绘制本次实测、官方中位数和快照总分榜首模型。

本地指标的 `report_metrics.py` 同步写出 PDF，优先使用 `--save-json` 的同名 PDF 路径；只有 `--report` 时与 Markdown 同名；都未指定时写入结果目录的 `<tag>_report.pdf`。已有分数时可用 `finish_report.py --scores WORK/scores.json --out WORK/AVGen-Bench_report.pdf`。完整十一项评测完成后，紧接官方聚合步骤执行以下命令，多轮运行按轮次顺序传入同一模型各轮的官方 JSON，各轮共同组成一份 PDF：

```text
python SKILL/scripts/finish_report.py --official-json FULL.json --plan WORK/plan.json --model MODEL --out WORK/AVGen-Bench_report.pdf
```

视听同步和唇形同步采用越小越好的原始误差。雷达图按同项官方榜单范围归一，误差反向，使所有轴向外均表示表现较好。
