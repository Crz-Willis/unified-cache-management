# SGLang UCM Direct Linker 逐层 PUT 设计

## 1. 目标与支持范围

`UcmLayerWiseLinker` 在 DSA prefill 提交一层的 KV 和 Indexer 写入后，为该层安排 PUT，使 I/O 可以与后续层的前向计算重叠。逐层 PUT、普通 PUT 和逐层 GET 共用页 key、pool bundle 和 Store shard 布局。拆层时的共享页和远端偏移见 [DSA Cache Layer Split 设计](../../../sglang_ucm_dsa_cache_layer_split_design.md)。

逐层 PUT 和 GET 按 `PP=1` 配置与验证。

| 场景 | 接入行为 |
| --- | --- |
| CUDA DSA eager prefill | 本层经 `set_mla_kv_buffer()` 提交缓存写入后触发逐层 PUT，含 chunked prefill。混部脚本默认是 TP=8、attention CP=8 的 `interleave` eager 路径 |
| Breakable / `tc_piecewise` prefill | 实际回放通过 Python setter 触发逐层 PUT。SGLang 按本轮形状选择回放或 eager，两者共用保存计划 |
| Full prefill Graph | 选择动态 `UcmLayerWiseLinker` 时，兼容补丁读取解析后的 `prefill.backend` 并在启动校验时报错。Decode Graph 有独立配置 |
| DSA Cache Layer Split | Mooncake PD prefill 按 CP rank 的持有层写入同一个共享对象，要求 PP=1 |

本设计对应 SGLang 的 UCM 兼容补丁。缓存工厂选中 `UcmLayerWiseLinker` 后，绑定依赖设备池的 `set_mla_kv_buffer()` 和 allocator 的 `_release_page_ids()`。实际逐层提交发生在前向调用 setter 时。版本选择和绑定顺序见第 6 节。 [启动参数校验](../../../ucm/integration/sglang/patch/v0520/server_args_patch.py#L83) · [混部脚本](../../../examples/sglang_asu_mix.sh)

`save_index` 是 Linker 实例内的保存计划编号。Scheduler 在解析输入后创建保存计划并填写 `batch.save_index`。TP worker 读取编号并设置 saver 的 `consumer_index`。每个 Linker 持有一个 `LayerwiseSaver` 和一张按编号索引的 `save_plans` 表。eager、Breakable 和 `tc_piecewise` 都通过 KV setter 调用 `save_layer(layer_id)`。后台任务用入队时记录的编号定位计划。

## 2. 类与接口

空心三角指向父类，实线箭头表示成员引用，虚线箭头表示类型依赖。连线端点的 `1` 表示另一端的一个实例恰好关联此端的一个实例，`0..*` 表示可以关联零个或多个实例。

```mermaid
classDiagram
    direction TB
    class UnifiedRadixCache {
        +linker
        +init_cache_linker(cache_linker)
        +check_hicache_events()
    }
    class UnifiedCacheLinkerWrapper {
        +cache
        +cache_linker
        +offload_nodes(node_ids)
        +take_completed_offloads(finish_count)
        +commit_completed_offloads(successes)
    }
    class UnifiedCacheLinker {
        <<abstract>>
        +lookup(rid, transfers)*
        +load(rid, transfers)*
        +start_layer_wise_loading()*
        +offload(transfers)*
    }
    class UcmDirectLinker {
        +adapter
        +pool_group
        +layer_done_counter
        -_load_queue
        -_load_thread
        -_offload_queue
        -_offload_thread
        -_offload_results
        +lookup(rid, transfers, resume=True)
        +load(rid, transfers)
        +offload(transfers, session_id=None)
    }
    class UcmLayerWiseLinker {
        +layerwise_save_enabled = True
        +saver
        +save_plans
        +put_wait_queue
        +put_wait_thread
        +begin_layerwise_save(transfers)
        +finish_forward(save_index, success)
        +get_layerwise_receipts(page_keys)
        +offload(transfers)
    }
    class LayerwiseSaver {
        +producer_index
        +consumer_index
        +save_layer(layer_id)
    }
    class _SavePlan {
        +transfers
        +page_ids
        +queued_layers
        +outstanding
        +prepared
        +forward_success
        +completion
    }
    class DevicePoolGroup
    class PoolTransfer
    class UcmDirectStoreAdapter {
        -_stores
        +lookup(transfers, page_keys, resume_from_pages=0)
        +prepare_load(transfers)
        +submit_offload(transfers, prerequisite_handle=0)
        +prepare_offload(transfers)
        +submit_prepared_offload_layer(prepared, logical_layer, prerequisite_handle=0)
        +check(task)
        +wait(tasks)
    }
    class UcmKVStoreBaseV1 {
        <<abstract>>
        +lookup_on_prefix(block_ids)
        +load_data(...)
        +dump_data(...)
        +wait(task)
    }

    UnifiedRadixCache "1" --> "0..1" UnifiedCacheLinkerWrapper : linker
    UnifiedCacheLinkerWrapper --> UnifiedRadixCache : cache
    UnifiedCacheLinkerWrapper --> UnifiedCacheLinker : cache_linker
    UnifiedCacheLinker <|-- UcmDirectLinker
    UcmDirectLinker <|-- UcmLayerWiseLinker
    UcmDirectLinker --> DevicePoolGroup : pool_group
    UcmDirectLinker ..> PoolTransfer : use
    UcmDirectLinker --> UcmDirectStoreAdapter : adapter
    UcmDirectStoreAdapter "1" --> "0..*" UcmKVStoreBaseV1 : _stores
    UcmLayerWiseLinker "1" --> "1" LayerwiseSaver : saver
    UcmLayerWiseLinker "1" --> "0..*" _SavePlan : save_plans
```

Wrapper 的 `cache_linker` 按 `UnifiedCacheLinker` 接口调用。逐层子类复用父类的 adapter、设备池、GET counter 和卸载队列。`LayerwiseSaver` 将本层工作交给 Linker 入队，子类的 `put_wait_queue` 接收已提交的 Store task。 [Linker 与保存计划](../../../ucm/integration/sglang/ucm_direct_linker.py#L1316) · [Adapter 逐层提交](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L835)

| 位置 | 职责 |
| --- | --- |
| `UcmDirectLinker` | 提供 pool 解析、`_page_transfers()`、Store 初始化、lookup、GET 和普通 PUT。普通 PUT 的轮询、回收与 FIFO 结果发布沿用现有 offload worker |
| `UcmLayerWiseLinker` | `begin_layerwise_save()` 登记计划并返回 `save_index`，`finish_forward()` 登记前向结果。按页 key 和物理页 ID 跟踪回执，供节点 ACK 和页释放使用 |
| `LayerwiseSaver` | 维护分配编号所用的 `producer_index` 和本轮前向所用的 `consumer_index`。`save_layer(layer_id)` 取当前编号，记录 ready event 并入队 |
| `save_plans[save_index]` | 保存 transfers、待保护的物理页 ID、已入队层、待处理层计数、描述符和批次 Future。预期层集合 `_save_layers` 从 Linker 的本地 bundle 推导 |
| `UcmDirectStoreAdapter` | `prepare_offload()` 复用加载的描述符准备逻辑，`submit_prepared_offload_layer()` 只提交当前层对应的 shard |
| SGLang 接入补丁 | `_CachePut` 负责完整页规划和事件轮询。allocator 的释放入口负责延迟仍受保护的页，树侧继续沿用节点 ACK 协议 |

### 2.1 当前 `UcmDirectLinker` 持有的对象

每个 Linker 实例持有下表中的成员。Store 实例由 `adapter` 管理，普通 PUT 的 `in_flight` 是 `_offload_worker()` 内部的局部队列。 [实例初始化](../../../ucm/integration/sglang/ucm_direct_linker.py#L129) · [普通 PUT worker](../../../ucm/integration/sglang/ucm_direct_linker.py#L1130)

| 实例成员 | 当前内容与用途 |
| --- | --- |
| `adapter` | `UcmDirectStoreAdapter`，管理各 pool bundle 对应的 Store，提供查询、GET、PUT 和任务等待 |
| `_kv_allocator`、`_kv_cache` | 对 SGLang 设备页 allocator 和设备 KV cache 的引用，用于解析设备池及其布局 |
| `pool_group`、`pools`、`page_size`、`num_layers` | SGLang 的设备池组、pool 名到设备池条目的映射、页大小和逻辑层数 |
| `_bundles`、`_layer_pointer_layouts` | Store 分组和片段布局，以及每个 pool 每层的显存基址、步长和片段定义，供生成传输地址 |
| `forward_stream` | 可选的前向 stream 引用，Linker 在其上记录传输依赖的前向完成事件 |
| `_pending_loads` | Scheduler 侧按请求 `rid` 暂存的 GET，等 `start_layer_wise_loading()` 将整批转入加载队列 |
| `_load_queue` | GET 工作队列。`start_layer_wise_loading()` 放入批次编号、请求映射及事件，`prefetch()` 也可放入预取任务。`_load_thread` 取任务 |
| `layer_done_counter` | 记录本地 GET 批次的逐层完成进度。完整设备池用 `LayerWiseLoadCounter`，拆层池用 `DsaLayerSplitLoadCounter` |
| `_completed_loads`、`_load_results`、`_requires_load_finish` | GET 批次结果。旧接口从 `_completed_loads` 取已处理的 `rid` 列表；有显式 finish 接口时，按加载编号从 `_load_results` 取 `Future[bool]`。兼容性标志用于选择路径 |
| `_offload_queue` | PUT 工作队列。当前 `offload()` 放入一次节点卸载在本 rank 的 transfers 和 ready events，`_offload_thread` 取任务 |
| `_offload_results` | 树侧 PUT 结果队列。卸载线程按节点接纳顺序写入布尔结果，供 Wrapper 消费 |
| `_load_thread`、`_offload_thread` | 两个 Python 后台线程。前者执行 GET，后者提交、轮询并回收普通 PUT |
| `_lookup_progress` | 按请求记录上次前缀查询的页 key、transfer 标识和命中页数，支持后续续查 |
| `_tp_rank`、`_tp_size`、`_dp_rank`、`_attn_dp_rank`、`_lookup_owner`、`_dump_ranks` | 当前 rank 信息，以及共享 Cache 场景中的查询与写入分工 |
| `_closed`、`_gc_frozen` | Linker 关闭状态和一次性 GC 冻结标志 |

### 2.2 逐层 PUT 的线程与队列

| 后台线程 | 工作队列 | 职责 |
| --- | --- | --- |
| `_load_thread` | `_load_queue` | 提交逐层 GET 并通知 counter。拆层时先提交持有层，再按层直接等待 |
| `_offload_thread` | `_offload_queue` | 处理普通 PUT、待提交的逐层 PUT 和节点 ACK。普通布局用 `check()` 轮询普通 PUT，拆层普通 PUT 直接 `wait()`。节点结果按 FIFO 写入 `_offload_results` |
| `put_wait_thread` | `put_wait_queue` | 专门消费已提交的逐层 PUT，直接 `wait()` 回收句柄。提交线程可以继续处理后续层 |

前两个线程由 `UcmDirectLinker` 启动，逐层子类再启动等待线程。逐层任务的提交与等待通过队列交接，同一 Store task 的句柄只由接收它的等待线程回收。

## 3. 前向计划与逐层提交

Eager、Breakable 和 `tc_piecewise` 的 DSA MLA prefill 都通过设备池的 `set_mla_kv_buffer()` 写入 MLA KV，并在同一个 UCM 包装里触发逐层保存。三条路径各自进入 attention backend，再由 `DeepseekSparseAttnBackend.forward_extend()` 或其 `_forward_trtllm()` 分支调用 setter。

| 执行模式 | 进入 attention backend 的函数 |
| --- | --- |
| CUDA DSA eager prefill | `RadixAttention.forward()` 直接调用 attention backend。混部脚本的 `CP=8 + interleave` 使用这条路径 |
| CUDA DSA Breakable Graph prefill | 回放执行 `breakable_unified_attention_with_output()`，融合路径执行 `bcg_mla_bmm_then_unified_attention()` |
| CUDA DSA `tc_piecewise` prefill | 回放执行 split op `unified_attention_with_output()`，融合路径执行 `mla_bmm_then_unified_attention()` |

UCM 的 runtime patch 在缓存初始化时包装设备池实例的 setter。包装先调用原 setter 提交本层 KV 写入，原调用返回后，若当前前向绑定了 saver，再调用 `save_layer()`。Graph 捕获和 warmup 时暂停 saver，真实回放和回落到 eager 均复用同一个包装与保存计划。 [UCM setter 包装](../../../ucm/integration/sglang/patch/v0520/layerwise_put_patch.py#L187)

三种模式共用同一套逐层 PUT 流程。

1. **规划本轮新填满的页。** Scheduler 解析输入后，UCM 创建 `save_plans[save_index]`、保护源页，并写入 `batch.save_index`。TP worker 用这个编号激活本轮 saver。
2. **通过 setter 触发保存。** 本层 Indexer 写入先提交，随后原 setter 提交 MLA KV 写入。UCM 的 setter 包装调用 `save_layer(layer_id)`。写入 rank 在当前 stream 记录 `ready_event`，并把 `(save_index, layer_id, ready_event)` 放入 `_offload_queue`。
3. **后台提交和收尾。** offload worker 根据 event 依赖提交本层 PUT，前向可以继续计算后续层。等待线程回收已提交的 Store task。Linker 汇总前向和各层写入结果，结算批次回执，再按第 4 节处理源页释放和树侧 ACK。

读取旧前缀时，SGLang 的缓存 getter 使用设备池注册的 UCM counter 按层等待 GET。混合批次只为 prefill 请求规划逐层保存，纯 decode 由树侧触发普通 PUT。target 与 MTP draft 共用 shard 的逐层写入时序仍需单独验证，当前 saver 在 target setter 处触发。这类布局需要普通 PUT 时，显式选择 `UcmDirectLinker`。

### 3.1 规划本轮刚填满的页

1. SGLang 的普通与 overlap 路径都在 `Scheduler.run_batch()` 中先执行 `resolve_forward_inputs()`，再调用 `forward_batch_generation(batch)`。UCM 在解析输入后调用 `_CachePut.prepare(batch)`。保存计划沿用树侧的 `RadixKey` 和链式页 hash，从 `req_to_token` 取得本轮刚填满页的 slots 快照。跨 chunk 填满的页取整页 slots。
2. 首次登记的页由写入 rank 按请求展开 `_expand()`，按 pool 合并后交给 `_page_transfers()` 生成 bundle 描述符。相同页 key 复用已有回执，物理页 ID 用来记录设备侧的归属。
3. Linker 按 `save_index` 登记本批计划、回执和源页 pin。Scheduler 将编号写入 `batch.save_index`。TP worker 在前向入口读取该编号并设置 `consumer_index`。无新页时，编号为 `-1`。
4. 前向收尾时，TP worker 清除 saver 绑定，Scheduler 按 `batch.save_index` 调用 `finish_forward()`，再把 batch 上的编号恢复为 `-1`。已登记计划但前向失败时，批次按失败结算。

### 3.2 本层 ready 后提交 PUT

#### 图 A　Scheduler 准备保存计划

```mermaid
sequenceDiagram
    participant C as Scheduler
    participant W as _CachePut
    participant L as UCM Linker
    participant S as LayerwiseSaver
    participant T as TP worker
    C->>C: resolve_forward_inputs(batch, future_map)
    C->>W: prepare(batch)
    W->>W: 规划完整页、计算 hash 并取得 slots
    W->>L: begin_layerwise_save(transfers)
    L->>S: 分配 save_index
    S-->>L: 返回 save_index
    L->>L: 登记 save_plans[save_index]、页回执和源页 pin
    L-->>W: 返回 save_index
    W-->>C: 返回 save_index
    C->>C: batch.save_index = save_index
    C->>T: forward_batch_generation(batch)
    T->>S: 设置 consumer_index = batch.save_index
```

#### 图 B　前向入队与卸载线程提交 PUT

图 B 和图 C 以负责写入的 rank 为例。

```mermaid
sequenceDiagram
    participant T as TP worker
    participant M as DSA 前向
    participant K as DSA KV pool
    participant S as LayerwiseSaver
    participant I as Linker 的 _offload_queue
    participant O as UCM offload worker
    participant L as UCM Linker
    participant A as UcmDirectStoreAdapter
    participant D as Store
    participant Q as put_wait_queue
    Note over T,S: consumer_index 已绑定本批 save_index
    T->>M: 执行原有 forward
    par 前向线程
        loop 每个预期层
            M->>K: 提交本层 Indexer 和 KV 写入
            K->>S: save_layer(layer_id)
            S->>L: _enqueue_save_layer(save_index, layer_id)
            L->>L: 记录 ready event，登记本层并增加 outstanding
            L->>I: put(_LayerPut)
            L-->>S: 入队完成
            S-->>K: save_layer 返回
            K-->>M: setter 返回，继续下一层
        end
    and 卸载线程
        loop 接收新层任务或重试待提交层
            alt 接收新任务
                O->>I: get()
                I-->>O: 返回 work
            else 重试到期
                O->>O: 从待提交队列 layer_puts 取 work
            end
            O->>O: _try_submit_layer(work)，按 save_index 找到计划
            opt 此批尚未准备
                O->>L: _page_transfers(lazy_addresses=True)
                O->>A: prepare_offload() 得到并缓存页描述符
            end
            alt 等设备事件就绪
                O->>O: event.query() 未就绪，放回 layer_puts 并继续处理其他任务
            else 事件已就绪或可透传事件句柄
                O->>A: submit_prepared_offload_layer()
                A->>A: 生成本层地址，查远端 shard
                A->>D: Dump() 提交本层写入
                D-->>A: 返回已提交的任务句柄
                A-->>O: 返回 tasks 和提交错误（如有）
                alt 已拿到 Store 句柄
                    O->>Q: put((work, tasks, submit_success))
                else 提交失败且没有句柄
                    O->>L: _finish_save_layer(save_index, False)
                end
                O->>I: task_done()
            end
        end
    end
```

- 在 CUDA DSA eager 路径中，Indexer 写入先提交，`dsa_backend.forward_extend()` 再经设备池的 `set_mla_kv_buffer()` 提交 KV 写入。UCM 包装该设备池实例的 setter，在原调用成功返回且本轮有激活的 saver 时调用 `save_layer()`。若两池分属不同 stream，记录 event 的 stream 必须依赖两边写入。Breakable 和 `tc_piecewise` 的触发条件见 3.3 和 3.4 节。
- `interleave` prefill CP 在各 CP rank 上重组完整的 Indexer 和 MLA KV，再提交本层缓存写入。TRT-LLM FP8 分支在 `_forward_trtllm()` 内执行需要的 KV gather，然后也调用 `set_mla_kv_buffer()`，因此复用同一个 setter 挂点。
- 每批只准备一次页 key、物理页行号和地址生成器。slots 快照就绪后，通过现有的 `_page_transfers(..., for_io=True, lazy_addresses=True)` 准备描述符，提交时只生成当前层地址。slots 快照和本层数据各自遵循其事件依赖。内置 PipelineStore 已支持 prerequisite 且本层事件有可用的原生句柄时，沿用事件透传。其他路径由 offload worker 用 `event.query()` 轮询就绪，期间继续处理其他就绪工作。
- 逐层 PUT 和逐层 GET 共用 `shards_by_layer` 查本地地址行，再由 `shard_indexes` 取 Store 的目标 shard。内置 PipelineStore 复用已编码的 block ID，自定义 Store 通过 `dump_data()` 接收显式下标。普通 PUT 同样使用对应的 shard 映射。
- offload worker 把 `(work, tasks, submit_success)` 放入 `put_wait_queue`，继续提交后续就绪层。`work` 保留编号、层号和 ready event，`tasks` 保留原生句柄与地址数组。单层部分提交失败时，adapter 一并返回错误和已提交句柄，等待线程仍回收已有任务，再登记失败。

#### 图 C　等待线程收取 PUT 结果并结算批次回执

```mermaid
sequenceDiagram
    participant T as TP worker
    participant S as LayerwiseSaver
    participant C as Scheduler
    participant L as UCM Linker
    participant Q as put_wait_queue
    participant P as PUT 等待线程
    participant A as UcmDirectStoreAdapter
    participant D as Store
    participant W as _CachePut
    par 前向退出
        T->>S: finally 将 consumer_index 复位为 -1
        T-->>C: 返回前向结果或传播异常
        C->>L: finish_forward(batch.save_index, success)
        L->>L: 记录 forward_success 并检查批次是否可结算
        C->>C: batch.save_index = -1
    and 等待线程收取逐层写入结果
        loop 每项已提交的逐层 PUT
            P->>Q: get() 等待队列有任务
            Q-->>P: 返回 work、tasks 和提交结果
            P->>A: wait(tasks)
            loop 当前层的每个 Store 任务句柄
                A->>D: Wait(task)
                D-->>A: 返回该任务的完成状态
            end
            A-->>P: 全部处理后返回或报告首个错误
            P->>L: _finish_save_layer(save_index, success)
            L->>L: 登记本层结果，outstanding 减 1 并检查是否可结算
            P->>Q: task_done()
        end
    end
    Note over L: forward_success 已登记且 outstanding 为 0 时结算本地批次 Future
    W->>L: num_completed_saves() 查询本地完成数
    L-->>W: 返回从队首连续完成的批次数
    W->>W: 对各 rank 的完成数做 MIN 归约
    W->>L: commit_completed_saves(save_count)
    L->>L: 解除源页 pin，把此前延迟释放的页归还给 allocator
```

- TP worker 仅在有计划时通过 `ContextVar` 暴露 Linker 持有的 saver，并在 `finally` 复位 `consumer_index`、清除上下文绑定。Scheduler 负责按原编号登记前向结果。后台始终用队列里的 `save_index` 查计划，因此前一批 PUT 未结束时，下一批也可以开始前向。
- `put_wait_thread` 用 `put_wait_queue.get()` 等待新条目，取出后用 Adapter 的 `wait(tasks)` 等这一层的全部 Store 任务。登记结果后释放地址数组和 event 引用。内置 PipelineStore 的原生 `Wait()` 在等待期间释放 GIL。卸载线程可以继续提交就绪层，并按接纳顺序推进已就绪的 ACK。 [卸载线程取任务与重试](../../../ucm/integration/sglang/ucm_direct_linker.py#L1179) · [卸载线程提交](../../../ucm/integration/sglang/ucm_direct_linker.py#L1543) · [等待线程取句柄与收尾](../../../ucm/integration/sglang/ucm_direct_linker.py#L1624)

### 3.3 Breakable CUDA Graph 回放

Breakable 回放会执行 SGLang 原生的 DSA Indexer 和 attention eager break。读取旧前缀时，SGLang 的缓存 getter 按层等待外部 GET。提交新 KV 写入后，UCM 的 setter 包装触发逐层 PUT。

`can_run_graph()` 由 SGLang 判断当前批次能否回放。runner 因本轮形状转入 eager 时，KV setter 包装仍在原写入提交后触发同一个保存计划。

**捕获和 warmup。** UCM 在 `capture()` 内暂停 saver 绑定。SGLang 在此阶段登记原生 eager break，真实回放时在 Graph 片段之间执行这些 Python 调用。`capture()` 在 `finally` 恢复 saver 上下文。

**实际回放。** TP worker 进入前向时用 `batch.save_index` 设置 saver 的 `consumer_index`，并用 `batch.hicache_consumer_index` 选中 GET 批次。SGLang 的 getter 从设备池取得加载 counter，KV setter 从 TP worker 的前向上下文读取本轮 saver。同一份 Graph 可以服务多个批次，每次使用当轮的加载与保存状态。

1. **读取外部前缀。** 普通 Indexer 通过 `bcg_dsa_indexer_prefill_split` 运行，K-pool Indexer 通过自己的 eager break 运行。读取旧 Indexer 数据时，设备池 getter 调用 `counter.wait_until(layer_id - pool.start_layer)`。MLA attention 读取旧 KV 时，`get_key_buffer()` 执行同样的逐层检查。GET 等待独立于保存计划。
2. **提交本层写入。** 回放先提交本层 Indexer 写入，再执行 `breakable_unified_attention_with_output()`。这个入口是 `unified_attention_with_output()` 的 eager break 包装，最终由 DSA backend 调用设备池的 `set_mla_kv_buffer()`。融合入口 `bcg_mla_bmm_then_unified_attention()` 也走同一个 setter。下图展示非融合路径。
3. **记录 ready event 并入队。** 原 setter 提交本层 KV 写入后，UCM setter 包装在本轮有 saver 时调用 `save_layer(layer_id)`。写入 rank 在当前 replay stream 上记录 ready event。如有跨 stream 写入，该 stream 必须先对写入 stream 建立依赖，使 event 在两池写入完成后就绪。三种模式都向 `_offload_queue` 提交 `(save_index, layer_id, ready_event)`，由第 3.2 节的后台线程完成写入。非写入 rank 只登记本地层进度。

**回放结束与失败。** TP worker 在前向退出时复位 saver 的 `consumer_index`。GET 等待或回放报错时，异常传到 Scheduler，由它调用 `finish_forward(save_index, False)`。此前已入队的工作和已提交的 Store task 继续收尾，批次失败回执在这些工作处理完后发布，源页 pin 随回执释放。

```mermaid
sequenceDiagram
    participant R as Breakable Prefill Runner
    participant G as Breakable 回放
    participant I as DSA Indexer
    participant C as GET layer counter
    participant A as DSA attention backend
    participant K as 设备池 setter 与 UCM 包装
    participant S as LayerwiseSaver
    participant Q as _offload_queue
    R->>G: 执行本轮 Graph
    loop 每层实际回放
        G->>I: bcg_dsa_indexer_prefill_split()
        opt Indexer 读取外部前缀
            I->>C: 缓存 getter 等待本层 GET
            C-->>I: 本层数据就绪
        end
        I-->>G: 返回，本层 Indexer 写入已提交
        G->>A: breakable_unified_attention_with_output() 调用 backend.forward()
        A->>K: forward_extend() 路径调用 pool.set_mla_kv_buffer(...)
        K->>K: 调用原 setter 提交本层 MLA KV 写入
        opt 原 setter 返回且本轮绑定了 saver
            K->>S: save_layer(layer_id)
            S->>S: 写入 rank 在 replay stream 上记录 ready event
            S->>Q: 入队 (save_index, layer_id, ready_event)
        end
        opt attention 读取外部前缀
            A->>C: get_key_buffer() 检查本层 GET
        end
    end
    G-->>R: 返回回放结果或传播异常
```

### 3.4 TC Piecewise CUDA Graph 回放

SGLang 的 `TcPiecewiseCudaGraphBackend` 用 `torch.compile` 分割前向。CUDA DSA 在这条图路径使用 MLA。Indexer split op 先提交本层 Indexer 写入，attention split op `unified_attention_with_output()` 或融合 split op `mla_bmm_then_unified_attention()` 再调用 DSA backend，进入同一个 `set_mla_kv_buffer()` 包装。真实回放时，这些 split op 的函数体在 CUDA Graph 子图之间执行。

1. KV setter 在编译期间跳过保存回调。安装 hook 后，`PrefillCudaGraphRunner.capture()` 暂停 saver 绑定，退出时恢复。
2. TP worker 为本轮设置外部 GET 的 consumer index。Indexer split op 读取前缀时经 `IndexKeyCache.get_buffer()` 等待本层数据就绪。这个等待由 SGLang 的缓存读取接口执行，使用设备池已注册的 UCM counter。只做 GET 的批次也走同一读取路径。
3. KV setter 调用原写入方法后，复用 eager 的 UCM setter 包装触发保存。写入 rank 在当前 stream 上记录 ready event，交给第 3.2 节的后台线程。若本轮没有保存计划，setter 只执行缓存写入。

验证 `tc_piecewise` 时，使用 attention CP=1、关闭 prefill CP 的 CUDA DSA 配置，并显式选择 `--cuda-graph-backend-prefill tc_piecewise`。确认请求实际发生 Graph 回放后再核对逐层 PUT。

### 3.5 写入归属

TP 切分布局沿用父类的分 rank block identity，各 rank 写自己命名空间里的完整本地页。TP 复制布局由各 `_dump_ranks` 域的第一个 rank 提交逐层写入，其余 rank 记录前向和层回调结果。各 rank 的 `save_index` 只用于本地查表，跨 rank 按接纳顺序对齐 FIFO。

在单节点 Fake ASU 的共享 DSA 页路径中，同一逻辑页的所有 CP rank 使用同一个 block ID，远端 shard 下标取模型层号。拆层时，Adapter 按模型总层数生成 key 中的组名，与完整副本一致。每个写入 rank 只提交自己持有层的 KV 和 Indexer。以 CP1 持有第 39–77 层为例，第 39 层的地址来自本地 bundle 的第 0 行，PUT 和 GET 都向 ASU 传入远端 shard 39。批次回执和节点 ACK 继续通过 attention CP、attention TP 组取 `MIN`。

## 4. 回执、树侧 ACK 与资源回收

**批次回执用于释放源页 pin，节点 ACK 用于更新缓存树和解除节点锁。** 一个保存批次只有一个布尔结果。任一层提交或等待失败，整批记为失败。等待线程收完已提交的句柄后，才把这个批次的 Future 设为 `False`。

| 阶段 | 完成条件与处理 |
| --- | --- |
| 出具批次回执 | `finish_forward()` 登记前向结果。预期层齐全、在途任务全部回收且本地结果成功时，批次 Future 结算为 `True` |
| 释放源页 | `_CachePut.check_events()` 对完成数量取 `MIN`，再由 `commit_completed_saves()` 清理共同完成的计划和源页 pin。写入成功或失败都不再占用对应的源页 pin |
| 发布节点 ACK | 已接纳的普通 PUT 和逐层 `_NodeAck` 共用结果 FIFO。逐层 ACK 依据关联的批次 Future 得出本地结果 |
| 更新缓存树 | `commit_completed_offloads()` 使用跨 rank 汇总后的节点结果。成功时标记外部副本，收尾时解除节点锁。节点拆分继续由 `replace_pending_offload_node()` 处理 |

完成回执通过 attention CP、attention TP 组同步。释放源页看共同完成数，标记外部副本看节点 ACK 的成功结果。I/O 等待和 Future 回调在保存状态锁外执行。 [回执汇总](../../../ucm/integration/sglang/patch/v0520/layerwise_put_patch.py)

**完成数从队首连续计算。** 一次 prefill 前向如果有待写入的新页，就建立一份保存计划。每个 rank 的 `num_completed_saves()` 按计划登记顺序扫描，遇到第一个未完成的 Future 就停止。Future 返回 `True` 或 `False` 都算完成。调度器对各 rank 的完成数取 `MIN`，把结果作为 `save_count`，只回收每个 rank 队首的这 `save_count` 个计划并解除源页 pin。 [本地完成计数](../../../ucm/integration/sglang/ucm_direct_linker.py#L1705) · [跨 rank 汇总](../../../ucm/integration/sglang/patch/v0520/layerwise_put_patch.py#L77)

例如，CP0 已完成第 0、1、2 批，CP1 已完成第 0、2 批，但第 1 批还有一层在写。CP0 上报 3，CP1 上报 1，`MIN = 1`，这轮只回收第 0 批的源页。等 CP1 的第 1 批结束后，第 1、2 批才可以一起回收。节点能否标记为已有外部副本，仍由节点 ACK 的成功结果决定。

### 4.1 页与批次回执的关联

现有 Wrapper 调用 `offload(transfers)` 时只传节点 transfers，里面带有页 key 和设备索引，确认也可能晚于对应的前向。Linker 按页 key 和物理页 ID 找到保存回执。同一计划的各页共享一个 Future。批次回执完成并清理计划后，页仍在使用期间保留其归属和结果，随对应设备页释放而清理。

### 4.2 节点卸载与 ACK

| 节点页的回执覆盖 | `offload()` 行为 |
| --- | --- |
| 没有页匹配逐层回执 | 交给 `UcmDirectLinker.offload()` 做普通节点 PUT |
| 全部页匹配逐层回执 | 对批次 Future 去重，登记 `_NodeAck`。全部成功时返回成功 ACK，任一失败时返回失败 ACK |
| 只有部分页匹配逐层回执 | `offload()` 返回 `False`。该节点本次卸载不入队，Wrapper 解除本次节点锁 |

[节点卸载分支](../../../ucm/integration/sglang/ucm_direct_linker.py#L1575)

`reset()` 暂停接纳并结束未封存的计划。提交和等待线程排空逐层任务及普通 PUT 后，清理旧 ACK 和页归属索引，Wrapper 沿用 reset/close 路径释放源页和节点锁。`close()` 在排空后停止 worker，最后关闭 adapter。

## 5. Store 接口分工

外部查询由 `UcmDirectLinker.lookup()` 发起。Adapter 对 DSA 页调用 `lookup_on_prefix()`，取共同的连续命中边界。直连 ASU 返回最后一个连续命中页的下标，`-1` 表示 miss。共享 DSA 页路径中，各 CP rank 查询同一个 key。Fake ASU 在文件创建后即可报命中，可能早于其他 rank 的 PUT 完成。保存回执由本次前向和本 rank 的 PUT 结果共同决定，用于树侧确认和源页回收。

## 6. SGLang 接入与 UCM 补丁

### 6.1 版本选择与绑定

`ENABLE_UCM_PATCH=1` 允许加载 UCM 的 SGLang 兼容补丁，选中动态 `UcmLayerWiseLinker` 的缓存实例才安装逐层 PUT hooks。v0.5.20 走 `patch/v0520`，v0.5.21 走 `patch/v0521`，两者共用 `v0520/layerwise_put_patch.py`。v0.5.22 进入兼容补丁路径时也使用 `patch/v0521`，由缓存工厂根据实际创建的 linker 绑定逐层 PUT hooks。检测到 SGLang 已提供原生动态 Linker 时，入口跳过兼容补丁，只安装命中日志包装。旧私有工厂的拆层特例由 `UCM_DSA_CACHE_LAYER_SPLIT=1` 选择。 [补丁入口](../../../ucm/integration/sglang/patch/apply_patch.py#L52) · [v0521 缓存工厂](../../../ucm/integration/sglang/patch/v0521/registry_patch.py#L74)

| SGLang 位置 | UCM patch 动作 |
| --- | --- |
| `mem_cache/registry.py` 的缓存工厂 | v0.5.20 包装 `_create_unified_radix_cache()`，v0.5.21 包装 `create_unified_radix_cache()`。两处均先注册 GET counter，再在选中逐层子类时绑定 saver。拆层的前向退出包装放在 saver 绑定之后 |
| `managers/scheduler.py` 的 `Scheduler.run_batch()` | 为带 prefill 输入的生成批次记录保存上下文，解析输入后调用 `_CachePut.prepare()` 并填写 `batch.save_index`，收尾时登记前向结果并复位编号 |
| `managers/tp_worker.py` 的 `TpModelWorker.forward_batch_generation()` | 读取 `batch.save_index` 并绑定 saver，再调用原方法，在 `finally` 清除绑定 |
| `mem_cache/memory_pool.py` 的 DSA KV pool setter | 在选中逐层子类的 DSA 实例上包装 `set_mla_kv_buffer()`。eager、Breakable 和 `tc_piecewise` 都由 setter 在本层两池写入提交后调用 `save_layer()` |
| `model_executor/runner/prefill_cuda_graph_runner.py` 的 `capture()` | 暂停捕获和 warmup 期间的保存绑定 |
| `mem_cache/allocator/paged.py` 的 `PagedTokenToKVPoolAllocator._release_page_ids()` | `free()`、`free_page_ids()` 及批量释放汇合于此。对启用逐层 PUT 的 allocator 实例记录页 pin，延迟仍被 pin 的页进入可分配列表，最后一次 unpin 时转交原释放逻辑 |
| `UnifiedRadixCache.check_hicache_events()` | 缓存实例改用 `_CachePut.check_events()`，汇总完成数量和结果，沿用 Wrapper 的 load/offload 消费和节点锁流程 |

普通和 overlap 路径共用 Scheduler 的 `resolve_forward_inputs()` 挂点。解析输入后为本批准备一次计划，Scheduler 负责正常返回或异常时的批次结算。PD mux 的 split-prefill 使用独立的 `forward_batch_split_prefill()` 路径，由树侧触发普通 PUT。

### 6.2 启动配置

单独验证 eager 时可显式传 `--cuda-graph-backend-prefill disabled`。默认混部脚本硬编码了 `--enable-prefill-cp` 和 `--cp-strategy interleave`。隔离 TP 或 Graph 时，可生成去掉这两项的临时副本，并设置 `ATTN_CP_SIZE=1`。只改变 attention CP 的大小时，原脚本依然会启用 prefill CP。

启动参数沿用 `--enable-unified-cache-external-linker --unified-cache-external-linker-backend dynamic`。用 `--unified-cache-external-linker-config` 选中子类并传入已有 UCM 配置。

```json
{
  "linker_module_path": "ucm.integration.sglang.ucm_direct_linker",
  "linker": "UcmLayerWiseLinker",
  "linker_extra_config": {"UCM_CONFIG_FILE": "/path/to/ucm_config.yaml"}
}
```

## 7. 验证方法

| 验证项 | 观察结果 |
| --- | --- |
| 缓存布局 | 普通和逐层 PUT 生成相同的 block ID 和 shard 下标。逐层 GET 写到对应的本地显存行 |
| 计划和故障收尾 | 覆盖相邻批次交错、重复或缺层、非写入 rank、部分提交失败、提前 ACK、混合回执节点及 `reset()` / `close()`。已提交任务恰好回收一次，源页 pin 和节点锁分别释放 |
| Eager / CUDA Graph | 分别启动 eager、Breakable、`tc_piecewise`。覆盖普通和 chunked prefill、实际回放和回落到 eager。Graph 捕获与 warmup 期间没有逐层 PUT 入队。选用 Full prefill 时，在启动校验阶段报错 |
| PUT / GET 端到端 | 用冷请求触发 PUT，等待写完后清设备缓存，重发同一请求检查外部命中和逐层 GET。Graph 用例核对实际回放，纯 GET 回放也应通过 getter 按层等待。注入单 rank 写失败后核对节点 ACK |
| I/O 与计算重叠 | 延迟早期层的 `wait()`，检查后续层仍可提交。在 GPU 时间线上对比写入区间、后续层前向和 prefill TTFT |

启动日志 `UCM layerwise saver enabled` 表示当前 worker 已完成绑定，并打印 `tp_rank` 和 `writer`。`UCM layerwise saver submitted first PUT` 与 `[CacheIO] op=layerwise_put` 分别表明本地提交和等待路径已走到。`[CacheIO]` 的 `completion` 字段表示等待方式，一行日志本身不能确认整个批次已经写完。 [绑定日志](../../../ucm/integration/sglang/patch/v0520/layerwise_put_patch.py#L147) · [提交与等待日志](../../../ucm/integration/sglang/ucm_direct_linker.py#L1529)
