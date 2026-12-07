# SGLang 服务接入与离线复验

通用 HTTP、现有客户端与本地 Python 流水线见[跨后端采集](portable.md)。下文的容器和挂载步骤仅适用于 SGLang 专用探针。

## 安装和快速验证

将 ZIP 解压至智能体的技能目录。安装后的入口应为 `<技能目录>/h3-inference-profiler/SKILL.md`。Codex 个人安装目录通常为 `~/.codex/skills/`；在已验收的 DeepSeek Harness 中，项目级目录为 `<工作区>/.dsh/skills/`。已有同名旧版时先保留副本。安装位置应稳定，因为服务端适配器会绑定挂载其中的文件。

在含 PyMuPDF 的 Python 环境中，从本 Skill 目录运行：

```bash
python -m pip install pymupdf
python scripts/reproduce.py /path/to/results
```

第一行仅在缺少依赖时执行。第二行读取随包的真实探针和阶段记录，导出中文 PDF、HTML 和中间 JSON，并核对第一个 forward 的 Block 17。不需要 Docker、GPU 或服务地址。示例的原始 MP4 未随包提供，依赖该视频读取帧数的指标可能缺测。

## 用自己的记录出报告

以下命令中的路径由用户提供；先创建输出目录。对 GPU 验收优先匹配原始探针和阶段记录中的 `metadata.request_id`。

```bash
python scripts/convert_probe_to_forward.py probe.json out/forward.json
python scripts/report.py out/forward.json out/report.pdf --mode full --stage-run stage-run.json --peak-memory-unit MiB
python scripts/verify_block.py probe.json out/report.pdf 1 17
```

最后两个数字是从 1 起算的捕获序号和真实记录中的 Block 标识。在缓存步选择该步实际存在的 Block。显存单位参数按部署源码确认。第一节显示七项请求指标；第二、三节用 CUDA Event 区间给出前向与各 Block 的 GPU 分项，FinalLayer 单列。注意力和 MLP 报整体调用，AdaLN 报投影，RMSNorm 仅含归一化。缺测值保留；CPU 历史采样单独注明。参见[测量口径](measurement.md)和[探针的调用边界](probe-history.md)。

## 已接入的 SGLang 实例

将 `assets/probe.env` 复制为部署自己的配置文件，修改 `CONTAINER` 和 `PORT`。在有 Docker 日志读取权限的目标宿主机上运行：

```bash
python scripts/measure_request.py --config /path/to/service.env --steps 20 --seconds 5 --probe --out out/stage-run.json
```

可用 `--base-url` 指定直连实例的 HTTP 地址。省略 `--probe` 发送普通请求。示例客户端发送固定的 T2VA 请求；不同媒体条件、高清再生成及其他 API 形态按原调用方的真实请求接入。该客户端的阶段解析针对已验收版本的日志格式，适合单请求测量。测评请求完成后按返回的请求 ID 寻找容器 `/work/probe/<request_id>.json`，再按上一节导出。配置模板中的 `PROBE_HOST_DIR` 用于标记相应宿主路径。

## 初次接入与恢复

已验证的服务为 SGLang multimodal_gen，nightly-dev-20261009-265efe5e 构建、MiniMax-H3 fl2va 变体、H100 / TP1、fp8 + Cache-DiT、torch.compile 和 breakable CUDA Graph 关闭、CUDA 13.2、PyTorch 2.14.1+cu130。适配文件是对应构建的完整源文件。不同构建先比较并迁移插桩点。模型变体和本次请求的 T2VA / FL2VA / Ref2VA 路由分别记录。

1. 在 Docker 宿主机核对镜像构建、目标容器、GPU 绑定、挂载和原部署定义。配置中的 `RUNTIME_ROOT` 是容器内运行时路径。v3 代码固定从 `/h3probe` 导入，并通过可写的共享目录 `/work/probe` 交换请求标记和结果。以实际挂载确认宿主路径。
2. 用 `python scripts/apply_probe.py --config /path/to/service.env --dry-run` 只读预览。它处理原验收场景用到的 bind mount、显式 GPU ID、host 网络等设置。命名卷、自定义网络、端口映射和其他 Docker 选项并非完整克隆。预览与实际部署不符时，在现有 Compose 或启动配置中追加同样的四个只读挂载，并沿用原配置回滚。模板中的 IMAGE、网关地址及宿主路径供人工核对，脚本不会按这些字段自动建网关或迁移卷。
3. 在用户确认的维护窗口，排空目标实例并核对在途请求。适配脚本的 `--apply` 会重建容器；执行前保留原始启动配置及容器可写层中需要保留的数据。确认预览与原配置吻合后执行 `python scripts/apply_probe.py --config /path/to/service.env --apply`。
4. 健康检查后直连验证普通请求、带标记的热请求、重叠请求。核对文件与请求 ID、普通请求零事件、按每次实际 forward 的 Block 数统计。导出同请求 PDF 并核对一个 Block，再恢复流量。
5. 在这个挂载方案下，`python scripts/restore_probe.py --config /path/to/service.env` 会重建容器并去掉本 Skill 添加的挂载。要逐项还原整套部署配置，应使用先前保留的原始编排或启动命令。

已实测的结果覆盖原 GPU0 实例及请求 15215438 的 GPU 数据。上述通用接入和恢复脚本在不同用户的全新实例上仍待实机验证；离线复验只验证转换、渲染及数值对照。
