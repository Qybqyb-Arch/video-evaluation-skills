# 固定样本子集与配置对比

单配置实验从每维 N 个不同提示词开始，`make_tasks_20perdim.py --per-dim N --videos-per-prompt K` 将每条扩为 K 个不同种子的任务，K 默认 5。单配置加 `--config steps20` 等参数；其他模型也可读取任务清单。在新的实验目录保存计划，每维 20 个提示词时，默认每配置 1100 个视频、每维 100 条。`full_meta_N.json` 是提示词输入，规划器生成的 `samples_meta.json` 是逐视频评分清单。每个配置使用相同的提示词、序号与 seed 以便比较。

无需部署 Bash 脚本也可通过目标环境的 Python 运行：调用 `scripts/make_ha_view.py`，提供清单、视频目录、动作标签目录和 `--strict`；默认在不能建软链接时复制文件。再按所需维度调用 `scripts/official_eval_dim.py`，传入 `--root`、`--config`、`--meta`、`--video-root`、`--ha-root`、`--out-dir` 和 `--dim`。配置名可使用真实实验标识，例如 `model-default`。设置目标环境的权重目录与实际设备，先做真实试评。单组结果从该配置的逐维 JSON 汇总。

## Bash 示例：明确要求比较三个步数时

复现原技能的 steps20/35/50 实验时，使用随包提供的 VBench 0.1.5 兼容实现、同一份提示词和相同生成设置。每配置按本次 K 生成，需要复现旧版单样本实验时显式传 `--videos-per-prompt 1`；结果标记为子集实验。把 SKILL 设为此技能的实际安装目录，WORK 设为一个独立的新工作目录，避免旧部署残留的模型路径或脚本覆盖本版。

```bash
set -e
: "${SKILL:?技能目录}" "${WORK:?本次实验目录}"
N="${VBENCH_PER_DIM:-20}"
bash "$SKILL/scripts/deploy.sh" "$WORK" "$N"
export VBENCH_ROOT="$WORK" VBENCH_PER_DIM="$N"
SUBSET="$WORK/subset_${N}perdim"
if [[ ! -f "$SUBSET/full_meta_${N}.json" ]]; then
  python3 "$WORK/make_subset_meta.py" --per-dim "$N" --src "$WORK/full_meta.json" --out "$SUBSET/full_meta_${N}.json"
fi
python3 "$WORK/make_tasks_20perdim.py" --root "$WORK" --per-dim "$N" --all-configs
```

**输入视频。** 已经有三个配置的视频时，将文件按 samples_meta.json 中的 video_name 放入各自的 `$SUBSET/videos_steps20`、`videos_steps35`、`videos_steps50`。其他生成模型可使用同一份任务清单和自己的生成程序。需要用 H3 兼容接口生成时，按服务的实际配置设置 VBENCH_GEN_MODEL（模型 ID 或服务端路径）、DEVICE（local、ssh:别名或 http:服务地址）和 ENDPOINT（完整视频 API 地址）。模型目录解析发生在生成服务端。使用专属实验目录，恢复时保持模型、设备和参数相同。可从该部署的模型清单确认 ID。

```bash
: "${VBENCH_GEN_MODEL:?服务端模型 ID}" "${DEVICE:?本次生成设备}" "${ENDPOINT:?本次视频接口}"
export VBENCH_GEN_MODEL
python3 "$WORK/gen_worker_20perdim.py" --device "$DEVICE" --endpoint "$ENDPOINT" --no-discover --dry-run
python3 "$WORK/gen_worker_20perdim.py" --device "$DEVICE" --endpoint "$ENDPOINT" --no-discover
```

**评估与汇总。** 在支持 CUDA 的评估机运行下面的命令。GPU 为该进程可分配的设备编号。若已有环境，使用自己的解释器并先运行自检。VBENCH_MODEL_NAME 设置为结果中应展示的模型名称。

```bash
: "${GPU:?评估 GPU 编号}" "${VBENCH_MODEL_NAME:?报告中的模型名}"
export VBENCH_MODEL_NAME
bash "$WORK/setup_env.sh" --root "$WORK" --with-detectron2
export VBENCH_PYTHON="$WORK/venv/bin/python"
bash "$WORK/download_weights.sh" --root "$WORK" --python "$VBENCH_PYTHON" --dims all
bash "$WORK/vbench_gpu_doctor.sh" --root "$WORK" --mode host
for cfg in steps20 steps35 steps50; do
  "$VBENCH_PYTHON" "$WORK/make_ha_view.py" --meta "$SUBSET/samples_meta.json" \
    --video-dir "$SUBSET/videos_$cfg" --out-dir "$SUBSET/ha_view/$cfg" --config "$cfg" --strict
  bash "$WORK/run_official_all_20perdim.sh" "$cfg" "$GPU" "$N"
done
python3 "$WORK/aggregate_official_vbench_20perdim.py" --root "$WORK" --per-dim "$N"
python3 "$WORK/export_scores_json.py" --root "$WORK" --per-dim "$N"
```

- 生成记录校验：`python3 "$WORK/verify_provenance.py" --manifest "$SUBSET/manifest_steps20.jsonl"`。验证实际记录的设备、任务号、字节数和 SHA-256；另与任务清单比对覆盖数。设备声明来自生成驱动，缺记录的历史素材标为来源未知。
- 质量验收：对照每个维度的预期数、逐视频明细和有限均值。保留共同提示词、seed 和各配置参数；任何维度缺失都应在对比表中标出。
