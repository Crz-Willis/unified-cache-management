# SGLang UCM 的 CP 与 PP 适配历史设计

> PP 适配已回退，方案暂停。当前 Linker 代码恢复到 UCM `201d8da4` 的实现，外部缓存按 `PP=1` 配置。当前用法见 [Direct Linker](docs/source/developer-guide/sglang_ucm_direct_linker.md) 和 [逐层 PUT](docs/source/developer-guide/sglang_ucm_layerwise_put_design.md)。

## 设计范围与代码来源

本文记录 UCM `5bfe0d87` 和配套 SGLang `8aec97f08b` 的历史方案。文中的“当前实现”指这两个提交的代码。共享全层 key 的方案停留在设计阶段。

| 场景 | 历史路径和范围 |
| --- | --- |
| mix 默认 CP | `sglang_asu_mix.sh` 启动 TP8、attention CP8、PP1，使用 `interleave` prefill CP，page size 为 64。未开启 attention DP 时，attention TP size 为 1 |
| 普通 DSA 混部 PP | 逐层 PUT 和 GET 按 stage 执行；现有示例为 PP2、每 stage TP4、attention CP1 |
| DSA 按 CP 拆层 | `layer_shard_enabled` 路径按 CP rank 持有层访问同一个全层对象，当前要求 PP1、attention TP1，并限制为指定的 Fake ASU 配置 |

不能把“CP 计算”“DSA 按 CP 拆层”和“PP 分层”视为同一个功能。mix 默认脚本开启 CP 计算，并未开启 DSA cache layer split。当前 PP 外部读还有 `dp_size == 1` 和 `world_size == pp_size * linker._tp_size` 的检查；这里 `_tp_size` 优先取 attention TP 组大小，因此不能据此宣称 PP 加 CP 的组合已经支持。

| 逻辑 | 所在位置 | 引入提交 |
| --- | --- | --- |
| attention CP 和 attention TP 组归约 | SGLang `UnifiedRadixCache._all_reduce_attn_groups()` | SGLang `63dc20ae6cc`，`[UnifiedTree] Add CP sync (#25395)` |
| linker 可恢复边界的 mask 交集 | SGLang `UnifiedCacheLinkerWrapper._sync_restorable_prefix()` | SGLang `5d92e60783`，`Add backend-independent linker core (#37151)` |
| PP stage 层号转换和缓存身份扩展 | UCM linker 与 adapter | UCM `213a11b7`，`ucm_direct_linker 适配pp场景` |
| 跨 PP 的外部前缀协商 | UCM `pp_prefix.py` | UCM `5bfe0d87`，`fix pp get问题 try v0` |

**CP 的上述同步是配套 SGLang 已有代码；跨 PP 的 `PrefixAgreement` 是 UCM 补充的逻辑。** 两者不能因为都调用 `all_reduce(MIN)` 就混为一个功能。

来源：[mix 脚本](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/examples/sglang_asu_mix.sh) · [PP 接入条件](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/patch/v0520/pp_prefix.py#L195) · [DSA 拆层支持范围](sglang_ucm_dsa_cache_layer_split_design.md)。

## key 和布局身份

### 页 key 和 block ID

`page_key` 标识请求中的逻辑页。SGLang 根据页 token、前序 hash 和请求 namespace 生成链式页 hash。同一请求、同一起点、相同页大小的逻辑页序列，是后续汇总对齐的依据。

`block_id` 是 UCM Store 使用的 16 字节 ID。当前公式为：

```text
block_id = MD5(UTF-8(身份前缀 + "|" + Store组名 + "|" + page_key))
ASU key  = BlockIdHasher(block_id) 的 8 字节结果
```

代码中的身份前缀叫 `self._block_identity_prefix`，由 `_identity_suffix()` 生成：

| 前缀字段 | 当前规则 |
| --- | --- |
| 模型身份 | 规范化的模型路径前缀和模型路径 SHA256 指纹 |
| PP rank | 始终加入，例如 `pp0` |
| PP 布局 | PP 大于 1 时加入 `ppsize{size}_l{start}n{count}` |
| TP rank | `rank_replicated=False` 时加入；PP 场景还加入 TP size |
| CP rank | 不加入 block ID 的身份前缀 |

来源：[身份前缀](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/ucm_direct_store_adapter.py#L353) · [block ID 计算](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/ucm_direct_store_adapter.py#L590) · [ASU key 计算](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/store/asu/cc/asu_store.cc#L90)。

### Store 组名与副本标记

Store 组名的基础形式为 `<最短池名>_<每层片段总字节数>x<组内层数>`；同一 linker 内若出现同名但不同布局的 bundle，再加入布局 hash 后缀。两个 PP stage 层数和每层片段大小相同，组名可以相同。因此当前 PP 的 block ID 不同，不能简单归因为 Store 组名不同。

`rank_replicated` 是 `DevicePoolGroup` 提供的布局标记。UCM 在 attention TP 组内解释它：为真时，各 attention TP rank 的相关缓存数据作为副本处理，block ID 不编码 TP rank；为假时，编码 TP rank 以区分数据分片。DSA pool assembler 明确设置 `rank_replicated=True`。这个标记描述布局，不执行数据复制，也不表示不同 PP stage 的层数据相同。

Store 的 `unique_id` 则用于区分 Store 实例的共享域和布局，当前包含 CP 坐标。它与 `block_id` 不是同一个 ID：本地 Store 域可以不同，远端逻辑页仍可以使用相同 key。

来源：[组名生成](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/ucm_direct_linker.py#L51) · [bundle 归组](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/ucm_direct_linker.py#L414) · [Store unique ID](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/ucm_direct_store_adapter.py#L370) · [SGLang DSA pool](https://github.com/yuanzhg078/sglang/blob/8aec97f08b279499077068f50b5187568612d73c/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L378)。

## CP 当前适配流程

### 初始化与查询分工

每个 rank 有自己的 SGLang Wrapper、UCM Linker、Adapter 和本地查询结果。Linker 优先使用 `params.attn_tp_cache_group` 取得 `_tp_rank` 和 `_tp_size`，因此它们不能直接当作启动参数里的全局 TP 坐标。

mix 默认 TP8、CP8 时，attention TP size 为 1。DSA 的副本标记使 block 身份不编码 TP rank，前缀也不编码 CP rank，所以相同模型、布局和 `page_key` 在各 CP 上生成相同的 block ID。

`_lookup_owner` 默认对持有数据的 rank 为真。`_select_store_ranks()` 在 `attn_cp_size != 1` 时直接返回，不进行共享 Cache owner 去重。因此 mix 默认路径是**各 CP 分别查询相同的页 key**，并非只让 CP0 查询再广播命中数。无持有层的 DSA 拆层 rank 属于例外，见后文。

来源：[rank 初始化](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/ucm_direct_linker.py#L193) · [owner 选择条件](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/ucm_direct_linker.py#L262)。

### 页查询与跨 CP 汇总

SGLang 先匹配设备缓存树，再对设备未命中的完整页生成 `tail_hashes`。各 rank 都执行同样的调用结构：

```python
# 每个 rank 分别执行，restorable 是当前进程的局部变量。
restorable = self.cache_linker.lookup(req.rid, lookup_transfers)
hit_pages = self._sync_restorable_prefix(
    restorable,
    num_pages=len(tail_hashes),
    device_hit_pages=0,
)
```

`UcmLayerWiseLinker` 继承 `UcmDirectLinker.lookup()`。查询没有额外的逐层入口；Adapter 按 bundle 计算 block ID，再查询 Store。GLM-5 的普通完整前缀路径使用 `lookup_on_prefix()`：Store 返回最后一个连续命中页的下标，Adapter 加一得到页数，再返回所有可恢复边界。例如连续命中 3 页，返回 `[1, 2, 3]`，含义是前 1、2、3 页都可恢复。

```mermaid
sequenceDiagram
    participant W0 as CP0 Wrapper
    participant L0 as CP0 UCM Linker
    participant A as ASU
    participant L1 as CP1 UCM Linker
    participant W1 as CP1 Wrapper
    participant G as attention CP 通信组
    W0->>L0: lookup(rid, 同一候选逻辑页序列)
    L0->>A: lookup_on_prefix(block IDs)
    A-->>L0: 连续命中结果
    L0-->>W0: 本地边界列表
    W1->>L1: lookup(rid, 同一候选逻辑页序列)
    L1->>A: lookup_on_prefix(block IDs)
    A-->>L1: 连续命中结果
    L1-->>W1: 本地边界列表
    Note over W0,W1: 各 rank 分别构造本地 0/1 mask
    W0->>G: all_reduce(MIN, mask0)
    W1->>G: all_reduce(MIN, mask1)
    G-->>W0: 共同 mask
    G-->>W1: 共同 mask
    Note over W0,W1: 各自取最大有效边界，得到相同 hit_pages
```

图中查询可以并发，先后顺序只用于展示调用关系。`_sync_restorable_prefix()` 不访问其他 rank 的 Linker 对象，而是通过参数取得本地结果；其他 rank 在同一轮 collective 中提交自己的 mask。通信组由初始化阶段提供。

假设查询 4 页，两个 rank 的结果不同：

```text
数组下标代表可恢复前几页    0  1  2  3  4
CP0 返回 [1, 2, 3]       [0, 1, 1, 1, 0]
CP1 返回 [1, 2]          [0, 1, 1, 0, 0]
逐项 MIN 后              [0, 1, 1, 0, 0]
最终 hit_pages = 2
```

0/1 mask 的 `MIN` 等价于 AND，所以结果是边界集合的交集。Wrapper 取最大有效下标，再计算 `host_hit_length = hit_pages * page_size`；page size 为 64 时，上例额外命中 128 个 token。

底层 `_all_reduce_attn_groups()` 依次在非单 rank 的 attention CP、attention TP 组上归约；两者都未归约且 TP 组大于 1 时才回退到 TP 组。mix 默认实际上归约 CP8 组，attention TP1 不需要通信。**这里是 `all_reduce(MIN)`，不是 `allgather` 后再计算。**

对于有稀疏合法边界的其他模型，不能用各 rank 最大值的 `MIN` 替代 mask 交集。例如 `{2, 4}` 与 `{2, 3}` 的交集最大值为 2，而 `MIN(4, 3)` 会错误地得到 3。当前 GLM-5 完整前缀边界连续，才可直观理解为连续命中页数取最小值。

来源：[UCM lookup](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/ucm_direct_linker.py#L702) · [Adapter 查询](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/ucm_direct_store_adapter.py#L620) · [SGLang match 与同步](https://github.com/yuanzhg078/sglang/blob/8aec97f08b279499077068f50b5187568612d73c/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L375) · [CP 和 TP 组归约](https://github.com/yuanzhg078/sglang/blob/8aec97f08b279499077068f50b5187568612d73c/python/sglang/srt/mem_cache/unified_radix_cache.py#L303)。

### 汇总对齐的前提

汇总接口只看“前 N 页是否可恢复”，不传输、比较或按 key 关联 block ID。它依赖调用方保证各 rank 处理同一请求、同一逻辑起点和相同候选页范围，并按一致顺序进入 collective。对于当前 CP 正常路径，同一逻辑页的 `page_key` 相同；TP 分片即使生成不同 block ID，也可以按相同逻辑边界汇总。

若一个 rank 查询 `[K0, K1, K2]`，另一个查询 `[K1, K2, K3]`，两者“前 2 页”的含义不同，不能直接这样归约。`_sync_restorable_prefix()` 本身不负责修复这种错位。绕过 Wrapper 直接调用 Linker 或 Store 查询，也不会自动触发 CP 同步。

### 命中后的逐层 GET 与 PUT

命中汇总确定本轮可以跳过计算的 token 前缀。后续数据搬运和 I/O 完成同步是另外两条流程：

1. **GET**：Wrapper 保存 hit marker，随后分配设备 slots、把加载路径接入缓存树并加锁，调用 `load()`。Linker 在 `start_layer_wise_loading()` 时打包本轮请求，后台按层提交读取；某层的 Store 任务成功等待后完成 layer counter，前向才能消费该层缓存。
2. **逐层 PUT**：Scheduler 在输入解析后选择本轮填满的页，创建保存计划并保护源页。DSA setter 提交本层设备写入后触发 `save_layer()`，后台等待依赖事件、提交该层 PUT，再由等待线程收回任务。前向成功、所有预期层都提交并且 I/O 成功后，本地计划回执才成功。
3. **完成项同步**：UCM `_CachePut.check_events()` 在 attention CP、attention TP 组汇总 FIFO 已完成数量和成功标记，再推进树侧完成处理和源页释放。它汇总的是异步 I/O 完成项，不能与前面的命中边界 mask 混用。

普通副本布局的写入 owner 按 attention TP 域选择。mix 默认每个 CP 的 attention TP size 为 1，因此各 CP 都有自己的写入 owner；现有 owner 选择没有把所有 CP 合并成一个写入域。

来源：[逐层 GET worker](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/ucm_direct_linker.py#L884) · [逐层保存计划](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/ucm_direct_linker.py#L1370) · [PUT 提交与等待](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/ucm_direct_linker.py#L1486) · [完成项同步](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/patch/v0520/layerwise_put_patch.py#L77)。

### DSA 按 CP 拆层的差异

开启 `layer_shard_enabled` 时，各 CP 只保留自己负责的常驻层。此时本地 Store 组按本地持有层数建模，计算 block ID 却统一使用全模型层数组名；所有 CP 访问同一个全层对象。远端 shard index 使用全局模型层号，本地地址仍按本 rank 的持有层定位。

查询继续经过上述 CP mask 汇总。没有持有层的 rank 返回所有候选边界，作为求交集的中性输入。GET 只恢复持有层，并在 owner 广播该层缓存前等待加载完成；PUT 只写持有层。当前 Fake ASU 的 key 创建即可能可见，因此共享 key 的存在性不等于全层完成，跨模式读回需满足既有的完整写入条件。

这部分已有独立的 [DSA 拆层设计与完整流程](sglang_ucm_dsa_cache_layer_split_design.md)，它当前的 PP1 限制仍然成立。

## 已回退的 PP 适配流程

### 按 stage 保存数据与生成 key

每个 PP stage 的 KV pool 只覆盖本 stage 层范围。模型调用 setter 时使用全局层号，UCM 逐层保存入口先换算为 `layer_id - pool.start_layer`，再定位 stage 内保存计划。当前远端 block 按 stage 独立组织。

以 64 层模型、PP2 等分为例，假设两边每层片段大小相同，组名都可以是 `kv_Bx32`：

```text
同一逻辑页 page_key = K

PP0 身份前缀：model-指纹_pp0_ppsize2_l0n32
PP1 身份前缀：model-指纹_pp1_ppsize2_l32n32

PP0 block_id = MD5(PP0身份前缀 | kv_Bx32 | K)
PP1 block_id = MD5(PP1身份前缀 | kv_Bx32 | K)
```

当前两个 block ID 不同，是身份前缀选择的结果。外层 MD5 公式保持不变，`213a11b7` 扩展了前缀中的 PP 布局字段。按 stage 分 block 是当前实现的存储组织方式，并非 PP 必须采用的规则。

来源：[stage 层范围注入](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/ucm_direct_linker.py#L337) · [全局层号转 stage 内层号](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/patch/v0520/layerwise_put_patch.py#L116)。

### 跨 stage 协商为什么单独实现

SGLang Wrapper 的 `_sync_restorable_prefix()` 只调用 attention CP、attention TP 归约，不包含 PP 组。SGLang Cache 虽有 `_all_reduce()` 和 `_pp_sync()`，其行为是先在 PP0 内归约，再沿 pipeline 将 PP0 的结果传给后续 stage；它不把所有 stage 的本地外部缓存命中数做交集。

PP stage 按流水线顺序接收请求、处理 microbatch 和交换结果。在普通 `match()` 中直接加入跨 PP 的阻塞 collective，需要额外保证请求和调用次序一致，否则可能与原有收发相互等待。当前 UCM 因而把协商放在请求进入正常 pipeline 之前，通过独立后台线程和 Gloo 组执行。

来源：[SGLang PP 同步语义](https://github.com/yuanzhg078/sglang/blob/8aec97f08b279499077068f50b5187568612d73c/python/sglang/srt/mem_cache/unified_radix_cache.py#L333) · [PP 协商实现](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/patch/v0520/pp_prefix.py#L32)。

### 请求入场前的命中协商

`bind_pp()` 保存原始 `linker.lookup`，创建 `PrefixAgreement`，再用 `agreement.lookup` 替换正常请求路径上的查询入口。独立 Gloo 组由所有参与进程创建；当前条件下覆盖该单副本的 TP 和 PP rank，而非只有每个 stage 的 TP0。

```mermaid
sequenceDiagram
    participant I as rank0 请求入口
    participant B as 各 rank 后台协商线程
    participant L as 各 rank 原始 UCM lookup
    participant G as 独立 Gloo 组
    participant P as 正常 PP 调度
    I->>I: 暂存请求并提交协商任务
    B->>G: leader 广播 rid 与完整候选 page_keys
    G-->>B: 所有 rank 得到同序查询任务
    B->>L: local_lookup(resume=False)
    L-->>B: 本 rank 可恢复边界
    B->>B: 检查本地逐层 PUT 回执并计算连续页数
    B->>G: all_reduce(MIN, 每个请求的页数)
    G-->>B: 共同页数
    B->>B: 保存 decisions[rid]
    B->>G: barrier 确保决定已安装
    B-->>I: 完成入口 Future
    I->>P: 放行原请求
    P->>P: 各 rank 将共同前缀绑定到请求
```

具体步骤如下：

1. leader 的请求入口暂存需要协商的请求，正常请求通道先返回空列表，避免该请求提前入场。
2. 后台按请求 token 和 namespace 生成同一份完整候选页 key，再广播 `(rid, keys)`。候选范围保留至少最后一个 token 不复用，并处理 logprob 上界；当前不为 embedding、multimodal、session 等被 `_keys()` 排除的输入建立外部前缀。
3. 每个 rank 使用保存的原始 `local_lookup(..., resume=False)` 查询自己的 Store。各 stage 在当前实现中查询不同的 stage block ID，但逻辑页序列相同。
4. `_local_count()` 按顺序检查边界，并检查该页在本进程的逐层 PUT 回执。遇到不连续边界、未完成回执或失败回执就截断；查询异常返回 0。
5. 对每个请求的连续可恢复页数执行 `all_reduce(MIN)`。这里处理连续前缀计数，不是通用稀疏边界的 mask 汇总。
6. 所有 rank 保存共同前缀，经过 barrier 后完成 leader 的入口 Future，再让原请求沿正常 PP 通道传递。各 rank 在入队时把决定绑定为 `req._ucm_pp_prefix`。

来源：[入口暂存](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/patch/v0520/pp_prefix.py#L76) · [本地计数](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/patch/v0520/pp_prefix.py#L99) · [广播与归约](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/patch/v0520/pp_prefix.py#L118) · [请求入口绑定](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/patch/v0520/pp_prefix.py#L220)。

### 共同前缀如何用于各 stage 加载

各 stage 已有的设备缓存长度可以不同，因此后续查询传入的尾部页 key 不一定从共同前缀的第一页开始。替换后的 `agreement.lookup()` 根据本次 `keys[0]` 在已协商完整前缀中的位置计算 offset，并检查页序列匹配，再返回尾部相对的 `[1, ..., count]`。

例如共同前缀为 `[K0, K1, K2]`，某 stage 已在设备上缓存 `K0`，它本次只查询 `[K1, K2, K3]`，就返回 `[1, 2]`，只加载 `K1`、`K2`。这种处理避免把各 stage 不同起点的尾部结果直接按下标跨 PP 归约。

各 stage 随后按本地层范围逐层 GET 和 PUT。I/O 回执和 FIFO 完成处理仍只在 stage 内的 attention CP、attention TP 组汇总；跨 PP 的入场命中协商并未把所有 stage 的 I/O 完成队列合并。

当前本地回执是进程内状态，释放源页时可以清除，重启后也不存在。没有回执不等于已验证远端整页完整。因此 `_local_count()` 可以过滤本进程已登记的在途写入，但不能替代持久化的远端完整性状态。

来源：[根据共同前缀定位尾部](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/patch/v0520/pp_prefix.py#L171) · [回执读取](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/ucm_direct_linker.py#L1435) · [回执释放](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/ucm_direct_linker.py#L1605)。

### PP 共享一个全层 key 的拟议方案

#### 目标与适用范围

对模型、页大小、KV dtype 和片段布局兼容的 DSA ASU 缓存，一页对应一个全模型层对象。PP stage 只决定读写哪些层，不改变该页的数据身份。PP1、PP2 和已有 CP 拆层在满足兼容条件时，可以读写相同对象，避免缓存随 PP 层分配变化而分裂。

初版范围限定为一个 TP 与 PP 组合的模型副本，要求 DP1、attention CP1、DSA 在 attention TP 内为副本布局，且不含 MTP draft pool；后端沿用已支持共享写入的 Fake ASU 配置。它不自动扩展到 TP 非副本布局、其他 Store 或 provider、PP 加 CP。当前共享 DSA 布局还有 PP1 判断，实施时需要显式扩展，而不是只修改 hash 字符串。

#### key 和全局层偏移

沿用现有完整副本的全层 key 编码，保留既定外层公式：

```text
统一身份前缀 = 与兼容 PP1 完整副本相同的前缀，沿用其中的字面 pp0
统一组名     = <池名>_<每层片段总字节数>x<模型总层数>
block_id     = MD5(UTF-8(统一身份前缀 + "|" + 统一组名 + "|" + page_key))
```

PP stage 的实际 rank、起始层和层数仍保留为运行与 I/O 元数据，但不进入这个共享对象的 key。计算 key 的全层组名与本地 `store_group` 解耦，复用已有 CP 拆层的思路；本地 Store 实例和显存注册仍可独立。

```text
64 层模型，同一页的 block_id = A

PP0 本地层 0～31 → A 的全局层 0～31
PP1 本地层 0～31 → A 的全局层 32～63
```

各 stage 都用模型总层数描述远端 `block_size`，保持一致的 `tensor_size_list` 和 `sglang_l1` 布局。提交 GET 或 PUT 时使用 `global_layer = pool.start_layer + local_layer` 作为远端 shard index；本地地址仍根据 stage 内层号取值。`sglang_l1` 对 KV、Indexer 分别按全模型 shard 数计算片段区间，因此仅统一 key、仍用 stage 层数计算偏移会访问错误位置。

来源：[当前共享布局入口](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/ucm_direct_linker.py#L339) · [全层 block 大小](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/ucm_direct_store_adapter.py#L489) · [本地行与远端 shard 分离](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/integration/sglang/ucm_direct_store_adapter.py#L795) · [ASU 片段偏移](https://github.com/yuanzhg078/unified-cache-management/blob/5bfe0d87a774f6880f5b91d539becd56abaf6653/ucm/store/asu/cc/asu_store.cc#L839)。

```mermaid
flowchart TD
    K["同一请求的逻辑页 K"] --> A["统一 block ID A 和全层布局"]
    A --> P0["PP0 写全局层 0 到 31"]
    A --> P1["PP1 写全局层 32 到 63"]
    P0 --> C["Wait 成功后登记本代次完成范围"]
    P1 --> C
    C --> R{"全部预期层和片段完成"}
    R -->|否| M["lookup 对该页返回 miss"]
    R -->|是| V["发布持久化 READY"]
    V --> Q["各 stage 查询 READY 前缀并过滤本地在途状态"]
    Q --> G["保留 PrefixAgreement 的 MIN 和入场 barrier"]
    G --> L["按共同前缀加载各 stage 负责的层"]
```

#### stage 命中汇总保持现有协商入口

保留当前 `PrefixAgreement` 的入口暂存、统一页序列、后台 Gloo 组、页数 MIN、barrier 和请求绑定流程。共享 key 不会让 SGLang 原有 CP 同步自动跨 PP 生效，也不要求重写整套 PP 协商。

需要改变的是本地“命中”的判定依据。当前 ASU 查询只传页 key，不传 stage 层范围：若所有 stage 改查相同 key，仅凭对象存在，它们可能都报告相同的过大页数。

```text
页面 K2：PP0 的层已写入，PP1 的层尚未写入

只查对象存在：  PP0 报 3，PP1 也报 3 → MIN = 3，不能发现缺层
按实际可恢复：  PP0 可到 3，PP1 只到 2 → 共同上限应为 2
```

第二行中的各 stage 真实范围，需要层完成状态才能计算，当前 key-only 查询不能直接给出。本方案优先选择“整页全部层完成后才对 lookup 可见”：远端未完成的 K2 对所有 stage 均视为 miss，随后继续使用现有 MIN 汇总。各 stage 仍可用本地回执保守过滤正在进行的写入，但不能用“回执不存在”推导远端完整。

稳定的完整页查询视图下，各 stage 查询同一页序列通常得到相同结果；保留 MIN 和入场 barrier，继续保证所有 stage 使用同一个决定。只让一个 owner 查询再广播可以作为后续优化，不纳入首轮改造。

#### 整页完成与可见性

以下是共享 key 方案需要新增的状态语义，当前代码没有实现：

| 状态 | 含义 | lookup 行为 |
| --- | --- | --- |
| 缺失 | 尚无有效数据对象 | miss |
| 写入中 | 只有部分全局层或片段完成 | miss |
| READY | 同一布局和写入代次的全部预期层及片段已完成 | hit |

各 writer 只有在对应 PUT 的 `Wait` 成功后才能登记完成层范围。协调方确认同一写入代次覆盖完整模型层，并包含每层所需的 KV、Indexer 片段后，才能发布持久化 READY 状态。完成状态要绑定对象、布局和写入代次，不能混合不同尝试的完成结果；对象删除或失效时，READY 也必须同步失效。

READY 判定应进入 provider 或 Store 的查询视图，使 `lookup_on_prefix()` 只统计 READY 页；仅在当前进程里增加一个布尔变量不足以支持进程重启和跨部署复用。具体元数据接口、发布原子性及重试规则需要随实现确定。已有未携带可信完成状态的部分对象不能仅凭 key 存在升级为 READY。

若要让 PP1 完整副本、PP 多 stage 和 CP 拆层互读，参与共享的所有写入路径都要遵循同一完成协议，包括普通 PUT 和逐层 PUT。只修改 PP 写入端，可以统一 key 编码，但不能让旧的、没有完成证明的 CP 或 PP1 对象自动获得可信可见性。

当前 Fake ASU 的文件创建即可报告存在，并不具备上述语义。当前本地 Future 回执也不提供持久化整页完成证明。共享 key 改造必须同时处理此项，否则跨 stage MIN 无法修复所有 rank 一起误报命中的情况。

#### 改造位置与保留内容

| 位置 | 拟议改动 |
| --- | --- |
| `UcmDirectLinker._create_adapter()` | 将本地 stage 层范围与模型全层布局分别描述，扩展共享 DSA 布局的适用条件 |
| `UcmDirectStoreAdapter._block_ids()` 及身份构造 | 使用兼容 PP1 的统一前缀和全层组名；保留既定 MD5 编码 |
| Store schema 和 `_prepare_transfers()` | 远端描述全层大小，使用全局 shard index，本地地址使用 stage 内行号 |
| ASU provider 或 Store 查询 | 新增可信的整页 READY 查询语义，处理失败、重启及对象失效 |
| 兼容的完整副本和 CP 拆层写入路径 | 普通 PUT 与逐层 PUT 都按相同代次和布局登记完成范围，支持与 PP 互读 |
| `PrefixAgreement._local_count()` | 查询 READY 页，保留连续性检查和本地在途写入过滤 |
| `PrefixAgreement._run()` 与请求入口 | 保留现有协商顺序、连续页数 MIN、barrier 和前缀绑定 |
| 逐层 GET 与 PUT | 保留队列、源页保护和层 counter，替换远端 key 与 shard 定位 |

按此方案，PP 分配变化只改变各 stage 的 I/O 层范围。跨配置复用仍要求相同模型身份、token namespace、page size、dtype、片段布局及 ASU namespace；同一个 key 不能用来掩盖不兼容的数据布局。

## 验证重点

### 当前行为对应的检查

| 检查 | 代码或用例 |
| --- | --- |
| CP 不进入共享 Cache owner 去重 | `test_unshared_or_cp_keeps_original_owner_policy`，位于 `test_sglang_dump_partition.py` |
| block ID 忽略 CP、区分非副本 TP 和 PP | `test_block_ids_ignore_cp_and_keep_nonreplicated_tp_separate`，位于 `test_sglang_direct_preparation.py` |
| 当前 PP 身份编码 stage 分配 | `test_pp_store_identity_includes_stage_allocation`，位于 `test_sglang_direct_preparation.py` |
| CP 拆层使用同一全层 key 和全局 shard | `test_shared_dsa_page_uses_global_shards_for_both_put_paths_and_get`，位于 `test_sglang_direct_preparation.py` |
| PP 入场暂存、回执截断与设备前缀 offset | `test_pp_admission_and_device_tail`，位于 `test_sglang_pp_prefix.py` |
| 稀疏边界必须取集合交集 | 配套 SGLang `test_restorable_prefix_intersects_sparse_rank_results` |

### PP 共享 key 方案的验收条件

1. 相同逻辑页在 PP1、PP2 和兼容 CP 拆层部署中生成相同 block ID；本地组名不同也不影响全层 key。
2. 两个 stage 的本地第 0 层分别访问正确的全局层区间。使用不同层的可辨识数据核对 KV 与 Indexer 的远端偏移，验证不会互相覆盖。
3. 仅一个 stage 写完、另一个在途或失败时，该页不得形成可复用的共同命中前缀。全部预期层写完并发布 READY 后才可命中。
4. 进程重启后，半成品仍然 miss，完整对象仍可命中；对象失效后不得遗留有效 READY 状态。
5. 各 stage 设备缓存前缀长度不同、多请求同时入场、部分页命中和连续 chunked prefill 时，协商结果仍绑定正确请求，加载尾部 offset 正确。
6. 改变 PP 层分配后，在布局兼容条件下复用旧的全层完整对象；不兼容的 dtype、片段布局或 namespace 必须拒绝复用或进入隔离域。

相关文档：[Direct Linker 当前实现](docs/source/developer-guide/sglang_ucm_direct_linker.md) · [逐层 PUT 设计](docs/source/developer-guide/sglang_ucm_layerwise_put_design.md) · [设备池与 ASU 布局](docs/source/developer-guide/sglang_ucm_pool_and_asu.md) · [DSA 按 CP 拆层设计](sglang_ucm_dsa_cache_layer_split_design.md)。
