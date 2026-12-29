# SGLang 0.5.21 · UCM Chunk PD 启动与烟测

在仓库根目录执行。默认运行 **C 场景**，P 端普通 Load，D 端 Prefetch。沿用原测试环境时可直接执行下面的启动命令。

## 切换场景

| 场景 | P_UCM_LOAD_MODE | D_UCM_LOAD_MODE | 第二轮验证目标 |
|---|---|---|---|
| A · 基线 | layer_wise | layer_wise | P 普通加载，D 接收全部 KV |
| B · 仅 P 预取 | prefetch | layer_wise | P 准入时预取，D 接收全部 KV |
| C · 仅 D 预取（默认） | layer_wise | prefetch | D 恢复存量，P 仅发送剩余 KV |
| D · 双端预取 | prefetch | prefetch | P、D 各自预取，P 跳过 D 已上报的前缀 |

换场景时先停服，再按表修改以下两行并重新启动。单机执行两行，双机在 132 只设 P、134 只设 D。恢复默认可执行 `unset P_UCM_LOAD_MODE D_UCM_LOAD_MODE`。

```bash
export P_UCM_LOAD_MODE=layer_wise
export D_UCM_LOAD_MODE=prefetch
```

## 单机 · 134（TP4 + TP4）

P 使用 GPU 0～3，D 使用 GPU 4～7，Router 同机。

```bash
bash examples/sglang_asu_pd_single_node.sh start
bash examples/sglang_asu_pd_single_node.sh smoke
bash examples/sglang_asu_pd_single_node.sh stop
```

## 双机 · 132 + 134（各 TP8）

两端使用相同的模型路径和 ASU 数据。默认 134 通过 SSHFS 挂载 132 的 `/home/cwc/data`，需免密 SSH 和可用的 FUSE。若已挂载同一份数据，在 134 启动前执行 `export SSHFS_ENABLE=0`。

**先在 132 启动 P**（141.111.65.132）

```bash
PD_ROLE=prefill bash examples/sglang_asu_pd_single_node.sh start
```

**再在 134 启动 D 和 Router，执行烟测**（141.111.65.134）

```bash
PD_ROLE=decode_router bash examples/sglang_asu_pd_single_node.sh start
PD_ROLE=decode_router bash examples/sglang_asu_pd_single_node.sh smoke
```

**停止时先在 134 执行第一行，再在 132 执行第二行。**

```bash
PD_ROLE=decode_router bash examples/sglang_asu_pd_single_node.sh stop
PD_ROLE=prefill bash examples/sglang_asu_pd_single_node.sh stop
```

## 查看结果

- 日志保存在 `/home/cwc/LOG/layer_split/current/`。P 看 `prefill.log`，D 和 Router 看 `decode.log`、`router.log`。将对应命令的 `start` 换成 `status` 可查状态。
- `smoke` 两次发送相同的 2,000 个条目，中间 Flush 两端设备缓存。ASU 数据会保留，重复测试时首轮也可能命中。
- 若实际输入为 7,788 tokens，页大小 64，第二轮最多命中 7,744 tokens（121 页，约 99.44%）。D 无本地命中时，A/B 预计传 122 页，C/D 完整恢复后只需传 44 tokens（1 个尾页）。
- 脚本启动时自动开启四处 INFO 日志。`smoke` 每轮显示请求期间本机新增的 `[UCM-PC]` 和 `[UCM-PD]` 行。双机在 132 上另查 `grep -E '\[UCM-(PC|PD)\]' /home/cwc/LOG/layer_split/current/prefill.log | tail`。并发请求可能混入输出，建议空载测试。
- `queued_pages` 表示普通 Load 已入队的 KV 页数。`restored_tokens` 表示 P 或 D 通过 Prefetch 发布的新增缓存量。按相同 `room` 对照 P 收到的 `decode_prefix_len` 和 D 完成的 `transfer_pages`（含尾页）。Router 的 `cached_tokens` 不能单独证明 D 端预取成功。

| 第二轮理想值 | P queued_pages | P restored_tokens | D restored_tokens | decode_prefix_len | transfer_pages |
|---|---:|---:|---:|---:|---:|
| A | 121 | — | — | 0 | 122 |
| B | — | 7744 | — | 0 | 122 |
| C | 121 | — | 7744 | 7744 | 1 |
| D | — | 7744 | 7744 | 7744 | 1 |

“—”表示该路径没有对应日志。若出现 `Disabling UCM decode linker prefetch`，检查 PP=1 且未使用 SWA。当前 UCM PD 默认关闭 LayerSplit。
