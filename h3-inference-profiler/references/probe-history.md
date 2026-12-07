# SGLang 探针实现说明

## 1. 插桩边界

| span | 包裹对象 | 归属 | 标签 |
|---|---|---|---|
| `mlp` | `MiniMaxH3MLP.forward` | 每个 Block 一次 | **MLP 整体** |
| `adaln` | `MiniMaxH3AdalnProj.forward` | 50 次在 Block 内，1 次在 FinalLayer | **AdaLN 投影** |
| `norm` | `_modulate_rmsnorm_scale_shift` 内的 `norm(x)` | Block 内 Norm1/Norm2 各一次，FinalLayer 一次 | **RMSNorm（仅归一化，不含 scale/shift）** |
| `dit_forward` | `MiniMaxH3DiTModel.forward` | 每个 forward 一次 | DiT forward |
| `probe_noop` | `dit_forward` 入口的空区间 | 每个 forward 一次 | 空 Event 区间（底噪） |

`block`、`attention` 保持 v2 的包裹不变；门控、warmup 排除、请求隔离完全沿用。

## 2. 预期计数（TP1 / fp8 / 无 AdaLN cache，每个完整 forward）

| span | 预期 | 备注 |
|---|---|---|
| block | 50 | |
| attention | 50 + 2 | 2 个在 Block 栈外，父节点为空 |
| mlp | **50** | |
| adaln | **51** | 50 Block + 1 FinalLayer |
| norm | **101** | 2×50 Block + 1 FinalLayer |
| probe_noop | 1 | 底噪样本 |

最终以 `metadata.call_counts` 的实际值为准。

## 3. 编译/融合影响

- 启动参数 `--enable-torch-compile false` → **未启用 torch.compile**，包裹函数不会被 trace，不存在因插桩改变图或算子融合的问题。
- `enable_breakable_cuda_graph` 默认 **False** 且启动参数未开启 → 没有 CUDA Graph 捕获，`torch.cuda.Event` 记录的是真实执行区间。
- 包裹只增加 Python 上下文与 Event 记录；Event 仅入队、不触发同步，不改变 kernel 融合。唯一可见副作用是每个 span 多 2 个 Event 记录（单 stream，串行标记）。
- 若将来启用 torch.compile，需要在包装函数上加 `torch.compiler.disable`，否则可能改变编译图与融合；本轮未加，仅在文档标注。

## 4. 离线检查结果

1. `ast.parse`：4 个文件全部通过。
2. 挂钩导入测试（一次性容器，GPU2）：
   ```
   hooks: {'MiniMaxH3MLP.forward': '_probe_mlp_forward',
           'MiniMaxH3AdalnProj.forward': '_probe_adaln_forward',
           'MiniMaxH3DiTModel.forward': '_probe_dit_forward',
           '_modulate_rmsnorm_scale_shift': '_probe_modulate_rmsnorm',
           'MiniMaxH3DiTBlock.forward': '_probe_block_forward',
           'MiniMaxH3Attention.forward': '_probe_attn_forward'}
   FAILED: none
   ```
   期间发现并修复打包问题：v3 目录原先缺 `profile_h3.py`，钩子会静默失败。
3. 门控与层级测试（一次性容器，GPU2，模拟 batch）：
   ```
   probe=off rid=offline-test-rid warmup=False events=0
   disabled file: False
   probe=on rid=offline-test-rid events=14 spans=7 batch=1
   enabled spans: dit_forward(no parent, 9.593ms) → probe_noop(0.007ms)
                  → block(9.485) → attention(0.051)/mlp(0.536)/norm(0.035)/adaln(8.782)
   counts: {dit_forward:1, probe_noop:1, block:1, attention:1, mlp:1, norm:1, adaln:1}
   ```
   说明：未启用时 0 事件、0 文件；启用时父子关系正确，空区间可测（0.007 ms 量级）。

