# SGLang UCM Linker 接入 DSA Cache Layer Split

## 1. 支持范围与部署

在 Mooncake PD prefill 中，SGLang 按 CP rank 拆分 DSA 的 MLA KV 和 Indexer 常驻层。UCM 通过动态 Linker 将各 rank 的持有层写入 ASU，并在前缀命中时按层读回。ASU 负责外部前缀缓存，Mooncake 负责 prefill 到 decode 的 KV 传输。

**同一逻辑页使用一个 ASU key，所有 CP rank 共写一个全层对象。** 每个 rank 用本地地址行定位显存，用全局模型层号定位对象里的 shard。满足同一共享布局的完整副本也可读写该对象。第 2 节给出 key 和偏移的具体算法。

### 1.1 启用条件

| 环节 | 当前实现 |
| --- | --- |
| SGLang 部署 | 使用提供 LayerSplit 设备池的 SGLang 构建，走 Mooncake PD prefill、`interleave` CP 和 eager prefill |
| UCM 设备池 | 由 `layer_shard_enabled` 选择路径。要求 `PP=1`、`pool.start_layer=0`、attention TP=1，CP 坐标与设备池的 shard 坐标一致。持有层使用固定布局的 KV 和 Indexer，并要求 `mtp_draft_device_pools` 为空 |
| ASU | 在 YAML 中选择 `ASU` pipeline 和 provider。各 CP rank 须将同一页路由到同一个对象，后端须支持各 rank 向该对象写入各自的偏移。示例使用一个执行文件 I/O 的 Fake ASU 节点 |
| 完整副本互读 | 两边使用 PP=1、attention TP=1，并使用相同的模型路径、页大小、KV 与 Indexer 片段布局、后端路由和 namespace。使用 fake 时还需要共享文件目录 |

拆层按上表的 PP=1 布局运行。 [Linker 初始化](ucm/integration/sglang/ucm_direct_linker.py#L141) · [共享页选择](ucm/integration/sglang/ucm_direct_linker.py#L338) · [共享页布局](ucm/integration/sglang/ucm_direct_store_adapter.py#L155)

### 1.2 启动方式

在仓库根目录启动单机 PD。默认开启拆层，按各自的 GPU 配置启动 Prefill、Decode 和 Router。

```bash
bash examples/sglang_asu_pd_single_node.sh start
bash examples/sglang_asu_pd_single_node.sh status
bash examples/sglang_asu_pd_single_node.sh smoke
```

独立部署 Prefill 时，使用专用脚本显式开启拆层。

```bash
UCM_DSA_CACHE_LAYER_SPLIT=1 bash examples/sglang_asu_pd_prefill.sh
```

Prefill 脚本固定传入 `--disaggregation-mode prefill` 和 `--disaggregation-transfer-backend mooncake`。开启拆层时再传 `--enable-dsa-cache-layer-split` 和 `--disable-prefill-cuda-graph`。`PYTHON_BIN` 用于选定 SGLang 环境，`UCM_CONFIG_FILE` 用于选定 Store YAML。独立运行 Prefill 时，端到端生成还需要单独启动 Decode 和 Router。 [单机 PD 脚本](examples/sglang_asu_pd_single_node.sh) · [Prefill 脚本](examples/sglang_asu_pd_prefill.sh) · [ASU 示例 YAML](examples/ucm_asu.yaml)

完整副本对照可用 `UCM_DSA_CACHE_LAYER_SPLIT=0` 启动单机 PD，也可用 `sglang_asu_mix.sh` 验证混部读写。两套脚本默认模型路径不同，做跨模式互读时应显式传相同的 `MODEL_PATH`，并满足第 1.1 节的共享布局条件。 [混部脚本](examples/sglang_asu_mix.sh)

## 2. 从模型层到 ASU 对象

| 模块 | 拆层职责 |
| --- | --- |
| SGLang DSA 设备池 | `LayerSplitDSATokenToKVPool` 决定持有范围。UCM 的 `build_device_pool_group()` 选取持有层的 KV 和 Indexer buffer，生成紧凑地址映射 |
| UCM Linker | 从 `_owned_layers` 构造本地 bundle。普通与逐层 PUT、逐层 GET 只处理持有层。空分片保留批次和 ACK 顺序 |
| UCM Adapter | `register_device_pools()` 注册本地地址。`shards_by_layer` 定位本地行，`shard_indexes` 提供远端模型层号，block ID 使用全层组名 |
| AsuStore | 注册本地常驻显存，按 `sglang_l1`、全层对象大小和 `shardIndex` 计算远端字节区间 |
| 前向和缓存树 | owner 调用广播前等待持有层，退出前向时回收 GET 消费记录。Wrapper 沿用 attention CP、TP 汇总 |

设备池的 `num_layers` 仍表示模型访问 counter 的层数。Entry 的 `layer_mapping` 则记录模型层号到紧凑 buffer 下标的关系。输入 SGLang pool 用零行占位保留模型层索引，组装 Entry 前必须按持有范围裁剪。这样 `buffer_meta` 的行数、行步长和页大小都从实际分配的 tensor 得出。KV 和 Indexer 同层归属，在 Adapter 中合为一个 Store group，地址列沿用 `[Indexer, KV]`。MR 注册沿用 Adapter 到 AsuStore 的链路，覆盖两池实际引用的显存区间。广播临时区由 SGLang pool 持有。

层分配沿用 SGLang pool 的 `_owned_local_layer_range()`，包含无法整除的情况。持有层为空时，`build_device_pool_group()` 返回空 Entry 集合，Linker 保留调度次序并跳过 Store I/O。查询返回全部候选边界，作为跨 rank 取交集的中性结果。GET 和普通 PUT 沿用空任务的完成流程，逐层保存按空的预期层集合结算。

[设备池组装](ucm/integration/sglang/dsa_layer_split.py#L12) · [UCM bundle](ucm/integration/sglang/ucm_direct_linker.py#L414) · [Adapter 设备池注册](ucm/integration/sglang/ucm_direct_store_adapter.py#L277) · [Adapter shard 映射](ucm/integration/sglang/ucm_direct_store_adapter.py#L772)

### 2.1 共享 key、本地显存地址和远端字节偏移

#### 共享 key 如何生成

共享布局的 block ID 由模型路径、`pp0`、全层组名和逻辑页 key 生成。CP rank 决定本地 I/O 归属。拆层时，本地 `store_group` 仍按持有层数生成，Adapter 计算 block ID 时按模型总层数重建组名，与完整副本的组名一致。

```text
身份前缀 = <模型路径规范化前缀>-<模型路径 SHA256 前 16 位 hex>_pp0
组名     = <池名>_<每层片段总字节数>x<层数>
block_id = MD5(UTF-8(身份前缀 + "|" + 组名 + "|" + 逻辑页 key)) 的 16 字节结果
ASU key  = BlockIdHasher(block_id) 的 8 字节结果
```

以 78 层、CP=4 为例，本地组名可以是 `kv_82176x20` 或 `kv_82176x19`，算 key 时统一用 `kv_82176x78`。完整副本直接用自己的 `kv_82176x78`。组名记录每层总字节数和层数。共用 ASU namespace 时，页大小、dtype 和 KV／Indexer 各自的字节数也要一致。切换到按层排布前先清理旧布局的缓存，因为同一个 key 对应的片段偏移已变更。

AsuStore 直接哈希 `block_id` 得到远端 key。对照日志时，先对齐 `page_key`，再确认各 CP rank 的 `block_id` 一致。脚本默认模型路径分别是混部的 `/home/models/GLM-5-FP8` 和单机 PD 的 `/home/models/GLM-5.2-W4AFP8`。模型路径不同会产生不同的 block ID。 [身份前缀](ucm/integration/sglang/ucm_direct_store_adapter.py#L335) · [Block ID](ucm/integration/sglang/ucm_direct_store_adapter.py#L565) · [ASU key](ucm/store/asu/cc/asu_store.cc#L90)

#### 本地地址与远端偏移如何对应

以 78 层、CP=2 为例。CP0 和 CP1 的本地地址表都从第 `0` 行开始，远端都访问同一个 ASU 对象 `A`。

| CP rank | 持有的全局模型层 | 本地显存地址表行号 | 远端 ASU 对象 | AsuStore 的 `shardIndex` |
| --- | --- | --- | --- | --- |
| CP0 | `0–38` | `0–38` | `A` | `0–38` |
| CP1 | `39–77` | `0–38` | `A` | `39–77` |

- **本地显存。** Adapter 用地址表行号查出当前 rank 的 KV、Indexer 显存指针。系统按连续区间分层时，地址表行号等于全局模型层号减去本 rank 持有的首层号。I/O 描述符的 `KVBuffer.buffer.region.addr` 保存实际指针，PUT 时用作源地址，GET 时用作目标地址。
- **远端 ASU。** Adapter 把从 0 开始的全局模型层号 `layer_id` 传入 Store 的 `shardIndex`。AsuStore 把这个下标乘以对齐后的每层步长，再按输入列顺序加上片段在层内的偏移，填入 `KVBuffer.offset`。

示例中的 KV、Indexer 实际片段长度分别为 `73728`、`8448` 字节，按 512 字节对齐后的远端步长分别为 `73728`、`8704` 字节。

```text
每层远端步长          = 8704 + 73728 = 82432
远端 Indexer 字节偏移 = layer_id × 82432
远端 KV 字节偏移      = layer_id × 82432 + 8704
```

CP1 读写第 `39` 层时，本地端从地址表第 `0` 行取显存指针，远端用 `shardIndex=39` 计算 Indexer 偏移 `3214848` 和 KV 偏移 `3223552`。完整副本模式下，本地地址表包含所有层，第 `39` 层的地址在第 `39` 行，远端两个字节偏移相同。

每个写入 rank 都给 ASU 配置相同的原始 `block_size`，即 `78 × 82,176 = 6,409,728` 字节。AsuStore 根据对齐步长计算 `6,429,696` 字节的远端布局容量，每次 I/O 使用片段的实际字节数。 [本地地址生成](ucm/integration/sglang/ucm_direct_linker.py#L575) · [远端 shard 下标](ucm/integration/sglang/ucm_direct_store_adapter.py#L770) · [远端偏移计算](ucm/store/asu/cc/asu_store.cc#L832) · [读写描述符](ucm/store/asu/cc/asu_store.cc#L945)

### 2.2 远端对象布局示例

下图以 78 层、CP=4 展示**一个逻辑页在共享 ASU 对象 `A` 里的布局**。四个 rank 都使用 `A` 的同一个 key。各 rank 的区间按全局层号连续排列，每层内部沿用 `[Indexer, KV]` 列顺序。

```mermaid
flowchart LR
    C0["CP0 层 0–19<br/>从 0 B 开始"] --> C1["CP1 层 20–39<br/>从 1,648,640 B 开始"]
    C1 --> C2["CP2 层 40–58<br/>从 3,297,280 B 开始"]
    C2 --> C3["CP3 层 59–77<br/>从 4,863,488 B 开始"]
```

以 CP1 的首个持有层 `20` 为例，本地取地址表第 `0` 行，远端用 `shardIndex=20` 计算两个区间。下表每行的字节区间包含起点，终点不计入当前片段。

| 对象 `A` 内的片段 | 起始字节偏移 | 终点字节偏移 | 字节数 |
| --- | ---: | ---: | ---: |
| 第 20 层 Indexer | 1,648,640 | 1,657,088 | 8,448 |
| Indexer 对齐填充 | 1,657,088 | 1,657,344 | 256 |
| 第 20 层 KV | 1,657,344 | 1,731,072 | 73,728 |

读写第 `20` 层时，Indexer 传输 `8,448` 字节，随后留出 `256` 字节填充让本层 KV 的起点对齐。下一层 Indexer 从 `1,731,072` 开始。整个对象的对齐后容量为 `6,429,696` 字节。

## 3. 普通 PUT、逐层 PUT 与 EXISTS

以下时序沿用 78 层、CP=2 的例子。各 rank 使用自己的 AsuStore 实例，通过同一个 Fake ASU 目录和节点 ID 访问页 `A`。

### 3.1 普通 PUT

缓存树保护要卸载的节点和源 slots。每个有持有层的 CP rank 由本 attention TP 组的写入 owner 提交本地持有层的显存源地址和全局层号。AsuStore 按全局层号生成 KV 和 Indexer 的远端偏移。以单页 `A` 为例，每个 rank 各提交 39 层、78 个数据条目。

```mermaid
sequenceDiagram
    participant W as 各 rank 的 SGLang 缓存树和 Wrapper
    participant U0 as CP0 Linker 和 Adapter
    participant U1 as CP1 Linker 和 Adapter
    participant S0 as CP0 AsuStore
    participant S1 as CP1 AsuStore
    participant K as KvClient 和 ASU

    W->>W: 接纳逻辑页 A 的卸载并保护本地源 slots
    par CP0 写模型层 0–38
        W->>U0: offload(A, CP0 源 slots)
        U0->>U0: 记录就绪事件并入队，后台按本地层准备地址
        U0->>S0: Dump(block_id, shardIndex 0–38, CP0 本地显存源地址)
        S0->>K: StoreAsync(A, 层 0–38 的远端字节偏移)
        K-->>S0: 返回 TaskId
        U0->>S0: 卸载线程直接 Wait
        S0-->>U0: 返回本地任务结果
        U0-->>W: 按接纳顺序上报本 rank 完成结果
    and CP1 写模型层 39–77
        W->>U1: offload(A, CP1 源 slots)
        U1->>U1: 记录就绪事件并入队，后台按本地层准备地址
        U1->>S1: Dump(block_id, shardIndex 39–77, CP1 本地显存源地址)
        S1->>K: StoreAsync(A, 层 39–77 的远端字节偏移)
        K-->>S1: 返回 TaskId
        U1->>S1: 卸载线程直接 Wait
        S1-->>U1: 返回本地任务结果
        U1-->>W: 按接纳顺序上报本 rank 完成结果
    end
    W->>W: 对完成数和逐项成功标记做跨 rank MIN
    W->>W: commit_completed_offloads() 更新节点并解锁
```

拆层的普通 PUT 由本地卸载线程提交当前节点，直接 `Wait()` 收齐该节点的 Store 任务结果，再处理下一个节点。Wrapper 按接纳顺序消费各 rank 的结果。任一 rank 写失败，本次节点卸载汇总为失败。

### 3.2 逐层 PUT

复用 `UcmLayerWiseLinker` 的 `begin_layerwise_save()`、DSA setter 和 `put_wait_queue`。Scheduler 选择本轮填满且待保存的逻辑页，在本 rank 建保存计划并保护源页。预期层由本地 bundle 推导。两个 rank 的 `save_index` 各自用于查本地计划，跨 rank 通过共同的批次顺序对齐结果。

```mermaid
sequenceDiagram
    participant S as CP1 Scheduler
    participant F as CP1 TP worker 和 DSA pool
    participant L as UcmLayerWiseLinker
    participant O as 卸载线程和 Adapter
    participant T as PUT 等待线程
    participant A as AsuStore 和 KvClient

    S->>L: begin_layerwise_save(本批页 key 和源 slots)
    L->>L: 保护源页，预期层为 39–77
    L-->>S: 返回本地 save_index
    S->>F: 前向绑定 saver 的 consumer_index
    par 前向继续计算
        loop 每个本地持有层
            F->>F: 提交本层 Indexer 和常驻 KV 写入
            F->>L: setter 调用 save_layer(layer_id)
            L-->>O: 记录 GPU 事件，入 _offload_queue
        end
        F-->>S: 退出前向并解绑 saver
        S->>L: finish_forward(save_index, success)
    and 卸载线程提交就绪层
        O->>O: 按批准备页 key 和地址布局，检查本层 GPU 事件
        O->>A: Dump(A, shardIndex 39, CP1 本地显存源地址)
        A-->>O: 返回 Store 任务句柄
        O-->>T: 把已提交任务交给 put_wait_queue
        O->>O: 继续提交模型层 40 等已就绪层
    and 等待线程收割任务
        T->>A: 直接 Wait 本层任务并消费结果
        A-->>T: 返回本层两池的写入结果
        T->>L: 登记层结果并减少 outstanding
    end
    L->>L: 前向退出且已提交 IO 收尾后完成本地回执
    L-->>S: 本地批次回执，供跨 rank 汇总
```

CP0 走相同流程，从 CP0 的本地显存读取模型层 `0–38`，写到共享对象 `A` 里对应的远端字节偏移。只有写入 owner 为实际写入常驻 buffer 的本地层排队。某层的 Wait 可以与下一层前向及提交重叠。前向和本地全部预期层都成功后，该 rank 的批次回执才成功。

树侧调用 `offload()` 时，以页 key 和物理页 ID 查找回执。节点的所有页均匹配时，`_NodeAck` 可以先于回执完成入队。卸载线程按接纳顺序发布结果，Wrapper 汇总后更新节点并解锁。源页 pin 则在各 rank 的批次共同完成后释放。节点部分匹配时的处理见逐层 PUT 设计。 [UCM 逐层 PUT 设计](docs/source/developer-guide/sglang_ucm_layerwise_put_design.md) · [逐层提交和等待](ucm/integration/sglang/ucm_direct_linker.py#L1486) · [树侧 ACK 入队](ucm/integration/sglang/ucm_direct_linker.py#L1575)

### 3.3 EXISTS

EXISTS 从前缀匹配发起。每个有持有层的 CP rank 查询同一个整页 key。AsuStore 返回连续命中前缀中最后一个命中页的下标，Adapter 再换算为可恢复的页边界。

```mermaid
sequenceDiagram
    participant W as 各 rank 的 SGLang Wrapper
    participant U0 as CP0 Linker 和 Adapter
    participant U1 as CP1 Linker 和 Adapter
    participant S0 as CP0 AsuStore
    participant S1 as CP1 AsuStore
    participant A as KvClient 和 ASU

    W->>W: 匹配设备前缀，生成剩余逻辑页 key
    par CP0 查询共享对象
        W->>U0: lookup(rid, 逻辑页 A)
        U0->>S0: LookupOnPrefix(共享 block_id)
        S0->>A: QueryAsync(A) 并 Wait
        A-->>S0: 返回对象 A 是否存在
        S0-->>U0: 返回最后命中页下标
        U0-->>W: CP0 的可恢复页边界
    and CP1 查询共享对象
        W->>U1: lookup(rid, 逻辑页 A)
        U1->>S1: LookupOnPrefix(共享 block_id)
        S1->>A: QueryAsync(A) 并 Wait
        A-->>S1: 返回对象 A 是否存在
        S1-->>U1: 返回最后命中页下标
        U1-->>W: CP1 的可恢复页边界
    end
    W->>W: 对页边界 mask 做 MIN，取最长共同前缀
    alt 两边的查询均命中 A
        W->>W: 登记外部 hit marker，供 load_back() 使用
    else 共同前缀未命中 A
        W->>W: 保留设备命中，A 走重新计算
    end
```

收到查询结果后，SGLang 的 `UnifiedCacheLinkerWrapper` 取共同的可恢复前缀。Fake ASU 按文件是否存在返回结果。比如 CP0 已经创建 `A`，CP1 的层还在写，两个 rank 都可能查到命中。 [Adapter 前缀查询](ucm/integration/sglang/ucm_direct_store_adapter.py#L620)

### 3.4 Fake ASU 文件读写

普通 PUT 和逐层 PUT 都按偏移直接写同一个文件。文件创建采用非截断模式，两个 rank 同时打开同一个 key 时，各自负责的偏移区间可以保留。 `Wait()` 返回成功表示对应 IO 任务完成。

文件一经创建，EXISTS 就可能返回命中。PUT 和查询并发时，GET 可能读到还没写入、读回为零的区间。使用 Fake ASU 验证跨模式读回时，先等所有 rank 的 PUT 完成。真实 ASU 接入需要验证多写入者、整页可见性和片段长度支持。

[ASU 提交与等待](ucm/store/asu/cc/asu_store.cc#L531) · [ASU 前缀查询](ucm/store/asu/cc/asu_store.cc#L371) · [KvClient 接口](kv_semantics/include/kv_client.h#L38) · [Fake ASU 读写和 EXISTS](kv_semantics/src/trans_provider/fake/fake_trans_provider.cc#L386)

## 4. 逐层 GET 与 CP 广播

### 4.1 接纳请求并启动加载批次

Wrapper 根据外部命中分配本地目标 slots，确定实际采用的前缀范围并保护相应节点。各 rank 使用同一组逻辑页 key，目标 slots 可以不同。一轮选中的多个请求在本 rank 共用一个加载批次。

```mermaid
sequenceDiagram
    participant S as 本 rank Scheduler
    participant W as 缓存树和 Wrapper
    participant A as 设备页分配器
    participant L as UcmDirectLinker
    participant C as DsaLayerSplitLoadCounter
    participant Q as _load_queue

    loop 本轮每个外部命中请求
        S->>W: load_back(req)
        W->>A: 为共同命中的前缀分配本地目标 slots
        A-->>W: 返回目标 slots
        W->>W: 确认可用前缀范围并保护节点
        W->>L: load(rid, 页 key 和目标 slots)
        L->>L: 展开 KV 和 Indexer，暂存在 _pending_loads
        W->>W: 记录 rid 对应的节点锁
    end
    S->>W: 为本轮 batch 启动加载
    W->>L: start_layer_wise_loading()
    L->>C: update_producer() 建立本批逐层 Future
    C-->>L: 返回本地 counter_index
    L->>L: 记录前序 GPU 准备事件
    L-->>Q: 整批入队，包含 counter_index、请求和事件
    L-->>W: 返回 counter_index
    W-->>S: 返回 counter_index
    S->>S: 设置 batch.hicache_consumer_index
```

Linker 的 `_pending_loads` 保存 I/O 参数，Wrapper 的 `pending_loads` 保存节点解锁信息。入队事件用于等待目标索引等前序准备工作。`DsaLayerSplitLoadCounter` 建批时预先完成非持有层的 Future，前向只等待本 rank 的持有层。 [UCM 加载批次](ucm/integration/sglang/ucm_direct_linker.py#L860) · [拆层 counter](ucm/integration/sglang/dsa_layer_split.py#L43)

### 4.2 本地 GET 与 owner 广播并行

`_load_worker()` 一次准备本批页 key 和目标行号，然后把本 rank 持有的层逐层异步提交给 Store。每层用自己的任务句柄，后台按模型层号登记。本地层全部提交后，同一个加载线程按层号顺序直接调用 `Wait()`。一层的全部任务成功就立刻通知前向，其余层的 IO 可以继续跑。图中 CP1 先提交模型层 `39–77`，再从层 `39` 开始等。CP0 同时处理自己的层 `0–38`。

```mermaid
sequenceDiagram
    participant L as CP1 加载线程和 Adapter
    participant A as CP1 AsuStore 和 KvClient
    participant C as CP1 DsaLayerSplitLoadCounter
    participant P1 as CP1 TP worker 和 DSA pool
    participant P0 as CP0 DSA pool

    par 后台加载 CP1 的持有层
        L->>L: 出队，等准备事件，按批 prepare_load()
        loop 提交模型层 39–77
            L->>A: Load(A, 全局层号作为 shardIndex, CP1 本地显存目标地址)
            A->>A: BuildKvBuffers() 计算远端字节偏移，绑定本地 MR 并提交 LoadAsync
            A-->>L: 返回本层任务句柄
            L->>L: 按模型层号记录任务
        end
        loop 按层等待，从模型层 39 开始
            L->>A: Wait(本层任务句柄)
            A-->>L: KV 和 Indexer 已写入常驻 buffer
            L->>C: complete(counter_index, layer_id - start_layer)
        end
    and 前向可先到达模型层 39
        P1->>C: set_consumer(batch.hicache_consumer_index)
        P0->>P0: 进入模型层 39 的 CP 广播
        P1->>C: owner 使用广播源前 wait_until(39)
        C-->>P1: 本层 Future 就绪
        P1->>P0: 从 CP1 常驻 buffer 广播该层 Indexer 和 KV
        Note over P1,P0: 两池各用自己的临时 buffer，沿用现有 collective 顺序
    end
```

#### 后台等待与前向等待的时机

沿用 78 层、CP=2 的例子。CP1 加载模型层 `40` 时，本地目标指针取自地址表第 `1` 行，远端用 `shardIndex=40` 定位共享 ASU 对象 `A` 中的该层。前向选中加载批次后，counter 按 `layer_id - start_layer` 找这一层的 Future。例中 `start_layer = 0`，所以前向等待的是 `wait_until(40)`。

| 到达顺序 | 第 40 层怎么推进 |
| --- | --- |
| 后台先完成 | 前向还在算更早的层时，CP1 后台就可以调用 `Wait()` 并在层 `40` 的整个 GET 成功后标记 Future 就绪。前向后续调用 `wait_until(40)` 会直接返回 |
| 前向先需要数据 | CP1 在读常驻 buffer 作为广播源之前等待 Future，CP0 可以先进入同一场广播。普通 getter、Indexer 访问和 KV 提前广播都经过 owner 就绪检查。`prefetch_kv_buffer()` 可以在层 `40` 正式计算前触发这次等待 |

后台按层号收结果。如果层 `40` 的 IO 比层 `39` 先完成，后台仍先消费层 `39` 的任务结果，再收层 `40` 的结果并标记其 Future。每层标记就绪时，其他持有层的 GET 可以继续执行。

#### 非 owner 如何消费该层

SGLang 原生的 KV 和 Indexer getter 调用 `wait_until(layer_id - start_layer)`。UCM 提供的 `DsaLayerSplitLoadCounter` 在查本批 Future 之前先判断层归属。

```python
if threshold not in self.owned_layers:
    return
```

以实测的 **78 层、CP=4** 为例，CP1 持有层 `20–39`，CP2 持有层 `40–58`。如果 CP1 先需要层 `40`，它的 `wait_until(40)` 直接返回，随后用自己的临时 buffer 参加 SGLang 原生广播。CP2 是层 `40` 的 owner，它的 `wait_until(40)` 会等本地 GET 的 Future。Future 就绪后，CP2 才能从常驻 HBM 取数据作为广播源。

CP1 使用的是 CP2 发出的广播数据，按 SGLang 的 collective 顺序等待临时 buffer 就绪。UCM 在 `_broadcast_tensor_from_owner()` 前补上持有层就绪检查，覆盖通过该入口发起的提前广播。 [UCM 广播前等待](ucm/integration/sglang/dsa_layer_split.py#L49) · [UCM 持有层等待](ucm/integration/sglang/dsa_layer_split.py#L74)

#### 常驻 buffer 与广播临时 buffer

拆层后，每个 CP rank 都有一层大小的 KV 临时区 `remote_kv_buffer`，Indexer 也在自己的 `LayerSplitIndexKeyCache` 中有一层大小的 `remote_buffer`。两块临时区各自随层复用。下表沿用 **CP=2** 时的模型层 `40`。

| CP rank | ASU GET | CP 广播 |
| --- | --- | --- |
| CP1，层 `40` 的 owner | 将 KV 和 Indexer 分别写入层 `40` 的常驻 HBM buffer | 从常驻 buffer 拷到各自的临时区，再从临时区发送 |
| CP0 | 只为自己持有的层提交 ASU GET | 用自己的 KV 和 Indexer 临时区接收层 `40` |

选中新的外部 GET 批次时，`set_consumer()` 先收尾上次尚未结束的 KV 广播，再清除 KV 和 Indexer 临时副本记录的层号。下一次广播按当前批次重取数据。

#### 前向退出与 counter 回收

| 事件 | 当前处理 |
| --- | --- |
| 缓存工厂初始化 | 先把 GET counter 注册到设备池和 TP worker，再安装逐层 PUT hooks，最后由拆层专用 `bind_worker()` 包装 `forward_batch_generation()` |
| 前向读取本 rank 最后一层 | `wait_until()` 只等待这一层的 Future。本 rank 后续仍要参加其他层的 CP 广播，消费记录保留到前向退出 |
| 正常或异常退出前向 | 外层 `finally` 调用 `release_consumer()`。如果 Future 已全部结束，直接移除该批记录，否则登记为待回收 |
| 后台 GET 收尾 | `load_finished()` 清理已退出前向、待回收的记录。成功加载按 Wrapper 的共同完成顺序消费并解锁，节点与 slots 的保护由加载结果生命周期管理 |

[前向退出包装](ucm/integration/sglang/dsa_layer_split.py#L103) · [counter 回收](ucm/integration/sglang/dsa_layer_split.py#L81) · [UCM 加载线程](ucm/integration/sglang/ucm_direct_linker.py#L883)

### 4.3 GET 失败与跨 rank 收尾

例如 CP1 加载第 `39` 层失败时，CP0 可能已经进入该层的广播。拆层加载线程首次发现提交或等待失败时，先给本批尚未完成的本地 Future 设置异常，再向父进程发送 `SIGQUIT`，触发 SGLang worker 组的故障退出。这个信号独立于当前 CP collective。加载线程同时通过 `finally` 尝试排空已提交的 GET 任务。

```mermaid
sequenceDiagram
    participant L as CP1 加载线程
    participant C as CP1 DsaLayerSplitLoadCounter
    participant G as SGLang 父进程
    participant P as CP0 和 CP1 前向

    Note over P: CP0 可能已进入模型层 39 的广播
    L->>C: fail(counter_index, error)
    C-->>P: CP1 等待本层的 Future 收到异常
    par 退出当前 CP 前向
        L->>G: 发送 SIGQUIT
        G-->>P: 触发 worker 组退出
    and 收尾已提交的 IO
        L->>L: 排空已提交的 GET，确认目标显存可安全回收
    end
```

拆层失败批次走 worker 组退出，缓存树及设备资源随进程生命周期回收。多卡故障注入需要确认对侧已进入广播时，父进程信号能触发整个 worker 组退出。

ASU `Wait()` 返回的错误统一计为失败，包括超时。GET 按本节的故障通道处理，普通 PUT 和逐层 PUT 按节点或批次的失败回执收尾。 [拆层失败通道](ucm/integration/sglang/ucm_direct_linker.py#L1041) · [KvClient Wait 接口](kv_semantics/include/kv_client.h#L59)

## 5. 验收与日志

### 5.1 验收步骤

单机 PD 的 `smoke` 通过 Router 发送两次相同请求，在第二次之前调用 Prefill worker 的 `/flush_cache`。观察第二次的 `cached_tokens`，再用 Prefill 日志确认恢复来源。构造冷请求时使用尚未写入的长前缀，Fake ASU 文件会跨进程保留。跨模式互读前确认写端各 rank 的 PUT 都已完成。 [单机 PD smoke](examples/sglang_asu_pd_single_node.sh#L311)

| 顺序 | 验证项 | 预期结果 |
| --- | --- | --- |
| 1 | 本地设备池和远端层号 | 78 层、CP=2 时每个 rank 注册 39 层。CP1 模型层 39 使用本地地址行 0 和远端 shard 39。覆盖不能整除的层数和空分片 |
| 2 | 共享 key 与分段写入 | 验证 CP0、CP1 和兼容的完整副本使用相同 key。各 rank 写入不同偏移后，检查同一个文件中各自写入的字节 |
| 3 | 普通 PUT、lookup 和逐层 GET | 验证普通和逐层 PUT 使用相同远端下标，GET 只为本地层发 IO。所有 rank 写完后，开关拆层并逐层比对读回的 KV 和 Indexer。延迟 owner GET 覆盖普通访问、KV 提前广播和临时副本切换 |
| 4 | 逐层 PUT、异常与生命周期 | 延迟某个本地 `Wait()`，后续层仍能提交。对侧进入广播后注入 GET 失败，验证先报告本地 Future 并通知父进程，再排空已提交任务。覆盖 reset/close、前向退出回收和完整副本回归 |

### 5.2 日志判读

| 日志 | 核对内容 |
| --- | --- |
| `UCM DSA layer split` | 检查每个 CP rank 的 `owned_layers` 和层范围 |
| `[CacheKey] shared_dsa` | 每个 Adapter 对 `put` 和 `get` 各抽样一次，最多打印前三个页 key 与 block ID。按相同 `page_key` 比较 PUT、GET 和不同 CP rank 的 `block_id` |
| `[CacheIO]` | 拆层的 `ordinary_put`、`layerwise_put`、`layerwise_get` 进入各自的等待路径时，首次打印 `completion=direct_wait`。逐层日志的 `layer` 可用于比对本 rank 的持有层，成功与否仍看回执 |
| `[CacheMatch]` | 请求级日志中的 `hit_external_tokens` 可用于与重发请求的 `cached_tokens` 对照。命中包装在 TP、attention CP 和 PP 坐标均为 0 的 rank 打印，逐层 I/O 仍按各 rank 的持有层发生 |

共享页布局由 linker 决定，provider 由 YAML 配置。真实 provider 的多写入者读写、整页可见性和多卡故障退出需要在目标环境实测。

[共享 key 日志](ucm/integration/sglang/ucm_direct_store_adapter.py#L841) · [缓存命中日志](ucm/integration/sglang/patch/cache_match_logging.py#L36) · [ASU 单测](ucm/store/test/case/asu/asu_store_test.cc) · [GET worker 单测](test/test_sglang_load_workers.py) · [逐层 PUT 单测](test/test_sglang_layerwise_put.py)
