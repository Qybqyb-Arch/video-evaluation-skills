# 从视频到官方结果

以下命令演示 Bash 环境下的操作。智能体可以用目标系统的工具完成同样的文件组织和运行步骤，保留官方采样和计分规则。

在准备好的环境中进入 `$REPO`。把 VIDEOS 设为评估机上真实的绝对路径，把 OUT 设为本批次新的结果目录。各维度可单独重试，重试使用新目录，避免混入旧分数。

## 已有视频的第一次评估

```bash
cd "$REPO"
: "${VIDEOS:?设置为一个视频或只含本批视频的目录}"
OUT="$(mktemp -d "$WORK/results-XXXXXXXX")"
python evaluate.py --mode custom_input --videos_path "$VIDEOS" \
  --dimension background_consistency --output_path "$OUT/background_consistency"
```

README 明确支持任意视频的六项为 subject_consistency、background_consistency、motion_smoothness、dynamic_degree、aesthetic_quality、imaging_quality。按请求把一项或多项传给 `--dimension`。扩展维度需检查该提交的实现和所需标签。例如 human_action 从文件名解析动作类别，随意命名的素材无法用于该维度的标准比较。目录模式读取顶层 MP4/GIF；需要提示词时，对单文件用 `--prompt`，对目录用 `--prompt_file` 指向 JSON 对象，如 `{"clip01.mp4":"A dog runs on grass"}`。文件名要与输入逐一对应。

## 采样与官方口径

“每维 N 条”取 N 个不同提示词。即使使用全部提示词，每个提示词默认生成 5 次，用户指定 K 次则按 K。若 K 与官方输入布局不同，保留所有副本及辅助标签，使用逐视频清单交给 `official_eval_dim.py --meta`（字段见 `samples_meta.json`），按自定义采样报告。可直接运行 `make_tasks_20perdim.py --root WORK --full --videos-per-prompt K`，读取 `WORK/full/tasks.json` 生成视频，用 `WORK/full/samples_meta.json` 跑动作标签视图和逐维评分。全量提示词可从官方 `VBench_full_info.json` 展开 prompt、dimension、auxiliary_info 和样本序号，按该运行器要求映射为 prompt、dimensions、aux_info 和 video_name。只有明确要求复现官方采样协议时才采用下述闪烁候选数；默认 5 次时记录筛选后的实得数，无需自动追加 20 个候选。

## 官方标准采样参考

对照 `vbench/VBench_full_info.json` 的 `dimension` 和 `prompt_en` 建立清单。一般每个提示词用不同 seed 生成 5 段，命名为原始提示词加 `-0.mp4` 至 `-4.mp4`；每维目录仅放对应视频，使用统一扩展名。可以在评估工作区用软链接把原素材组织成该布局。temporal_flickering 按官方协议每提示词先生成 25 段 MP4，执行静态筛选，最多保留 5 段。核对过滤报告中每个提示词的实得数量，若不足应补采或标注覆盖不足。

以下命令假设 `VIDEOS` 下有各维度的同名子目录。若所有标准视频放在同一层，把 input 指向那一层。按需缩短维度列表可用于先测一项。

```bash
set -e
cd "$REPO"
: "${VIDEOS:?设置标准视频根目录}" "${OUT:?设置本批次新结果目录}" "${SKILL:?本技能在评估机的目录}"
dims=(subject_consistency background_consistency motion_smoothness dynamic_degree
      aesthetic_quality imaging_quality object_class multiple_objects human_action
      color spatial_relationship scene temporal_style appearance_style overall_consistency temporal_flickering)
for dim in "${dims[@]}"; do
  input="$VIDEOS/$dim"
  if [[ "$dim" == temporal_flickering ]]; then
    python -c 'from vbench.utils import init_submodules; init_submodules(["dynamic_degree"], local=True)'
    python static_filter.py --videos_path "$input" --result_path "$OUT/static-filter"
    input="$OUT/static-filter/filtered_videos"
  fi
  python "$SKILL/scripts/check_standard_input.py" --meta vbench/VBench_full_info.json --dimension "$dim" --videos "$input"
  python evaluate.py --mode vbench_standard --videos_path "$input" \
    --dimension "$dim" --output_path "$OUT/$dim"
done
```

如用户需要多卡，在同一命令中把 `python evaluate.py` 换成 `torchrun --standalone --nproc_per_node="$GPUS" evaluate.py`，按实际分配设置 GPUS 和 CUDA_VISIBLE_DEVICES。

## 验收和计分

逐维核对 `*_full_info.json` 里的 `video_list` 与计划样本，并检查 `*_eval_results.json` 的维度键、有限数值和明细覆盖。核查缺文件警告、空列表、重复路径及无法解码的视频。标准模式即使缺样本也可能写出结果。另报实际进入分母的数量，例如 color 仅对 GRiT 检出目标的片段计分。记录期望和实测数量，定位问题后只重跑受影响的维度。自定义模式和子集可报告实际维度分数。

完整标准 16 维验收后，用该次运行的 16 个结果文件计算综合分。以下沿用上面的 dims 数组，每个维度仅选一个验收过的 JSON，用维度目录区分可能重复的时间戳文件名。

```bash
set -e
mkdir -p "$OUT"
(
  cd "$OUT"
  files=()
  for dim in "${dims[@]}"; do
    matches=("$dim"/*_eval_results.json)
    [[ ${#matches[@]} == 1 && -f "${matches[0]}" ]] || exit 1
    files+=("${matches[0]}")
  done
  zip evaluation_results.zip "${files[@]}"
  python "$REPO/scripts/cal_final_score.py" --zip_file evaluation_results.zip --model_name scored-model
)
```

报告 Quality、Semantic、Total 三项和原始结果目录。综合分脚本会为缺维补零，所以覆盖检查必须先于计分。[官方采样协议](https://github.com/Vchitect/VBench/tree/master/prompts) · [评估入口](https://github.com/Vchitect/VBench/blob/master/evaluate.py) · [综合分实现](https://github.com/Vchitect/VBench/blob/master/scripts/cal_final_score.py)

## 生成独立 PDF

报告随本批工作目录交付。报告解释器需要 PyMuPDF 1.24 或更新版本（例如使用该解释器执行 `-m pip install "PyMuPDF>=1.24"`）。可设置 BENCH_REPORT_PYTHON 为已安装 PyMuPDF 的报告解释器路径，评分环境会用它渲染。也可在该轻量环境读取保存的结果并重建 PDF。报告使用随技能携带、标明来源的榜单快照。逐维名次是插入快照后的数值参照。抽样、部分覆盖和自定义采样在报告中分别注明。

在输出目录准备可选的 `report_context.json`，也可将 `BENCH_REPORT_CONTEXT` 指向该文件。根据真实运行记录填写 `model`、`version`、`date`、`generation_hardware`、`scoring_hardware`、`generation_settings` 和 `scorer_version`。未记录的项目留空。报告首页显示本次配置，后续页面列出实测分、覆盖数、各项榜首、官方中位数、参考名次和雷达图。雷达图同时绘制本次实测、官方中位数和快照总分榜首模型。

三配置导出 `export_scores_json.py` 时，在分数 JSON 同目录生成同名 PDF。单配置子集的批量 Bash 驱动在该配置的结果目录生成 `report.pdf`。使用其他运行方式时，把下面一条命令作为评分流程的最后一步。RESULTS 指向一个配置本次的 `*_result.json` 目录。META 是按视频展开的本次评分清单。`--dimensions` 可限定本次明确选择的维度。

```text
python SKILL/scripts/finish_report.py --results-dir RESULTS --meta META --model MODEL --config CONFIG --scope 本次抽样口径 --out WORK/VBench_report.pdf
```

全量官方入口、自定义视频走官方原始输出时，使用同一命令，将 RESULTS 指向仅含本次运行的 `*_eval_results.json` 及配对的 `*_full_info.json` 的根目录。没有另行制作逐视频元数据时可省略 `--meta`；报告核对上游实际输入与返回的明细，完整标准集的样本覆盖按上文另行验收。补做三配置报告可用 `finish_report.py --scores VBENCH_ALL_SCORES.json --out REPORT.pdf`。
