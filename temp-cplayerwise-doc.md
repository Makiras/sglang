# GLM5 DSA CP Layer-Split KV Cache

本文记录当前代码中 GLM5 + DSA + CP layer-split KV cache 的实现状态。设计目标是让 target/main model 的 L1 GPU KV cache 按 layer 分布在 CP ranks 上，同时尽量保持 page slot、HiCache L2、P/D transfer 和 draft/MTP KV 的既有语义。

## 1. Scope And Invariants

当前实现只针对 target/main model 的 GLM5 + DSA + attention CP 场景。

核心不变量：

```text
每个 CP rank 只 resident 一部分 target/main layers
每个 layer 本身是完整 layer，不切 hidden/head
draft/MTP KV 不做 layer split，继续使用原 append pointer layout
decode 侧仍按 full-layer destination buffers 注册
```

示例：

```text
PP-local layers: layer0..31
CP size: 4

rank0 owns layer0..7
rank1 owns layer8..15
rank2 owns layer16..23
rank3 owns layer24..31
```

这里的 ownership 只影响长期 resident L1 buffer 和相关传输映射，不改变 token/page allocator 的语义。

## 2. Layer Ownership

Ownership 的计算在 runner 层完成，pool 只消费结果。

代码路径：

```text
python/sglang/srt/model_executor/model_runner_kv_cache_mixin.py
  _get_dsa_cp_layer_split_owned_layers(...)

python/sglang/srt/mem_cache/memory_pool.py
  MLATokenToKVPool.__init__(..., owned_layer_ids=...)
  MLATokenToKVPool._init_layer_ownership(...)
```

`_get_dsa_cp_layer_split_owned_layers(...)` 根据 env、DSA model、draft worker、CP size 和 PP-local layer range 计算当前 rank 的 global layer ids：

```text
disabled / draft worker / non-DSA / cp_size <= 1
  -> owned_layer_ids = None

enabled target DSA CP
  -> owned_layer_ids = PP-local layers split by CP rank
```

`_init_layer_ownership(...)` 将这个结果落到 pool 内部：

```text
owned_layer_ids
layer_to_local_idx: global_layer_id -> compact local buffer index
resident_layer_num = len(owned_layer_ids)
```

默认未开启 layer-split 时：

```text
owned_layer_ids = range(start_layer, end_layer)
resident_layer_num = layer_num
```

开启 layer-split 时，buffer list 是 compact 的。所有 resident buffer 访问必须通过：

```text
has_layer(global_layer_id)
get_device_local_layer_idx(global_layer_id)
```

## 3. L1 GPU Pool Layout

主 KV 和 DSA INDEXER 都只为 resident owned layers 分配 L1 buffer。

代码路径：

```text
python/sglang/srt/mem_cache/memory_pool.py
  MLATokenToKVPool.kv_buffer
  DSATokenToKVPool.index_k_with_scale_buffer
```

当前布局：

```text
main KV resident buffer:
  kv_buffer[device_local_layer_idx][page/token slot]

DSA INDEXER resident buffer:
  index_k_with_scale_buffer[device_local_layer_idx][page slot]
```

`device_local_layer_idx` 是 compact local index，不等于 `layer_id - start_layer`，除非未开启 layer-split。

对外 pointer list：

```text
MLATokenToKVPool.get_contiguous_buf_infos()
  -> 返回 resident owned main KV ptrs

DSATokenToKVPool.get_state_buf_infos()
  -> 返回 resident owned INDEXER ptrs
```

DSA INDEXER 明确区分 storage buffer 和 compute buffer：

```text
get_index_k_with_scale_storage_buffer(layer_id)
  -> 只返回本 rank resident owned buffer
  -> save path 使用

get_index_k_with_scale_buffer(layer_id)
get_index_k_continuous(...)
get_index_k_scale_continuous(...)
get_index_k_scale_buffer(...)
  -> compute path 使用
  -> non-owned layer 会先 fetch 到 compute workspace
```

这样避免 save path 意外触发 CP collective。

## 4. Prefill Save Path

Prefill 新生成的 target/main KV 和 INDEXER 只写入 owner rank 的 resident L1。

主 KV save 路径在 attention backend 内按 ownership guard：

```text
python/sglang/srt/layers/attention/dsa_backend.py
python/sglang/srt/layers/attention/flashattention_backend.py
```

逻辑：

```python
if token_to_kv_pool.has_layer(layer.layer_id):
    token_to_kv_pool.set_mla_kv_buffer(...)
```

DSA INDEXER save 路径：

```text
python/sglang/srt/layers/attention/dsa/dsa_indexer.py
  _store_index_k_cache(...)
  fused_store_index_k_cache(...)
```

逻辑：

```python
if token_to_kv_pool.has_layer(layer_id):
    buf = token_to_kv_pool.get_index_k_with_scale_storage_buffer(layer_id)
    fused_store_index_k_cache(...)
```

非 owner rank 不写 resident L1。计算需要的 non-owned layer 数据由 compute fetch 处理。

`cp_allgather_and_save_kv_cache(...)` 保持 dense-MHA CP full-pool save 语义，不承载 GLM DSA layer-split ownership 判断。

## 5. Compute Fetch And Overlap

计算某一层时，每个 CP rank 都需要能读取该层的完整 main KV 和 INDEXER view。长期 resident L1 仍只保存 owned layers。

代码路径：

```text
python/sglang/srt/mem_cache/memory_pool.py
  uses_layer_split_compute_fetch()
  ensure_index_kvcache_ready_for_compute(layer_id)
  start_kv_layer_fetch_for_compute(layer_id, stream)
  wait_kv_layer_fetch_for_compute(layer_id, handle)

python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py
  _start_main_kv_fetch_during_indexer(...)

python/sglang/srt/layers/attention/dsa_backend.py
  _start_main_kv_fetch_for_dsa(...)
  _get_ready_main_kv_for_dsa(...)
```

读取规则：

```text
owned layer:
  直接使用 resident L1 buffer，同时参与 broadcast collective

non-owned layer:
  从 owner rank fetch 到本 rank compute workspace
```

workspace 生命周期：

```text
pool 持久持有单个 KV compute buffer
pool 持久持有单个 INDEXER compute buffer
non-owned layer 计算时复用对应 workspace
当前不做跨 layer prefetch
```

Overlap 只针对 existing KVC：

```text
forward_mla:
  -> ensure_index_kvcache_ready_for_compute(layer_id)
  -> start_kv_layer_fetch_for_compute(layer_id, stream) for existing main KVC
  -> run indexer/topk compute

dsa_backend:
  -> wait_kv_layer_fetch_for_compute(layer_id, handle)
  -> sparse attention reads ready main KVC
```

因此 overlap 的对象是：

```text
main KVC fetch
  overlaps with
DSA indexer/topk compute
```

新生成 KV 的保存仍沿用 DSA backend 原 save path，只在 owner rank 写 resident L1，不属于 existing KVC fetch overlap 流程。

## 6. HiCache L1 <-> L2

HiCache L2 host memory 继续作为 page cache 使用。L1 GPU pool 是 layer-split resident layout，L2 host pool 仍保持 full PP-local layer layout。

代码路径：

```text
python/sglang/srt/mem_cache/memory_pool_host.py
  HostDeviceLayerMappingMixin
  MLATokenToKVPoolHost.load_to_device_per_layer(...)
  MLATokenToKVPoolHost.backup_from_device_all_layer(...)
  MLATokenToKVPoolHost.backup_from_device_per_layer(...)
  DSAIndexerPoolHost.load_to_device_per_layer(...)
  DSAIndexerPoolHost.backup_from_device_all_layer(...)
  DSAIndexerPoolHost.backup_from_device_per_layer(...)
```

host/device layer 映射：

```text
full-layer device pool:
  device_layer_id = host_layer_id

layer-split device pool:
  global_layer_id = host_pool.start_layer + host_layer_id
  if device_pool.has_layer(global_layer_id):
      device_layer_id = device_pool.get_device_local_layer_idx(global_layer_id)
  else:
      skip this layer on this rank
```

L2 -> L1 load：

```text
HybridCacheController.start_loading()
  -> host pool loops host_layer_id
  -> non-owner rank returns without copying
  -> owner rank copies host layer slice into compact device local layer
```

L1 -> L2 backup：

```text
HybridCacheController.start_writing()
  -> mem_pool_host.backup_from_device_all_layer(...)
  -> full-layer device pool uses original all-layer fast path
  -> layer-split device pool loops owned layer mapping and calls per-layer backup
```

新增/复用的 per-layer transfer 覆盖 layer-first device 到 page-first host 写回：

```text
transfer_kv_per_layer_mla_lf_pf(...)
transfer_kv_per_layer_direct_lf_pf(...)
```

DSA INDEXER 作为 sidecar pool 跟随相同 page indices，通过 `PoolTransfer` 和 `pool_transfers` 进入 host copy。主 KV 和 INDEXER 使用同一批 page slot 语义。

当前实现不改变 L2 之后的 storage 语义；这里处理的是 L1 GPU compact resident layout 与 L2 host full-layer page layout 之间的转换。

## 7. P/D Transfer

Prefill 侧 target/main KV 按 owned layers 发送。Decode 侧仍按 full-layer destination ptr list 注册。

代码路径：

```text
python/sglang/srt/disaggregation/prefill.py
  kv_args.prefill_layer_ids = token_to_kv_pool.owned_layer_ids

python/sglang/srt/disaggregation/common/conn.py
  PrefillServerInfo.layer_split_kv_cache
  CommonKVManager.get_layer_split_ptrs_with_pp(...)
  CommonKVManager._select_dst_ptrs_by_layer_ids(...)

python/sglang/srt/disaggregation/nixl/conn.py
  layer-split main prefix disables old flat prepared dlist path
```

`prefill_layer_ids` 只描述 source pointer list 的 main-model prefix。

无 draft：

```text
src_ptrs = main_owned_layer_ptrs
len(src_ptrs) == len(prefill_layer_ids)
```

有 draft/MTP：

```text
src_ptrs = main_owned_layer_ptrs + draft_ptrs
len(src_ptrs) >= len(prefill_layer_ids)
```

映射规则：

```text
main prefix:
  src local_i maps by prefill_layer_ids[i]
  dst index = global_layer_id - prefill_start_layer

draft suffix:
  only CP0 includes draft suffix
  dst index = main_layer_num + draft_i
```

CP 传输语义：

```text
SGLANG_DSA_CP_LAYER_SPLIT_KV_CACHE:
  target/main KV by owned layers
  owner CP ranks send their main layer prefix
  CP0 additionally sends draft suffix when present

SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER:
  all CP ranks send page slices for every registered ptr
```

两者互斥，因为一个按 layer ownership 分工，一个按 page slice 分工。

DSA INDEXER state ptr list 使用同样的 main prefix + optional draft suffix 约定。main state ptrs 按 `prefill_layer_ids` 映射，draft state suffix 保持 CP0 positional mapping。

## 8. Draft / MTP Compatibility

Draft/MTP worker 不进入 target/main layer-split ownership：

```text
model_runner_kv_cache_mixin.py
  if self.is_draft_worker:
      return None
```

原因是当前实现只拆 target/main model 的 resident L1。draft KV 继续保持原来的 full-view CP 语义和 append pointer layout：

```text
kv_data_ptrs = main_kv_ptrs + draft_kv_ptrs
state_ptrs = main_state_ptrs + draft_state_ptrs
```

P/D layer-split 只改变 main prefix 的映射关系。draft suffix 不带 main `prefill_layer_ids` 语义，只按原有 append 位置由 CP0 发送。

## 9. Feature Flags

新增开关：

```text
SGLANG_DSA_CP_LAYER_SPLIT_KV_CACHE
```

启用后，runner 只在满足以下条件时传入 owned-layer subset：

```text
target/main worker
DSA model
attention CP size > 1
env enabled
```

互斥开关：

```text
SGLANG_DSA_CP_LAYER_SPLIT_KV_CACHE
SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER
```

互斥检查在 `CommonKVManager` 初始化时执行。Bootstrap server 会把 `layer_split_kv_cache` 放入 `PrefillServerInfo`，decode 侧按 prefill server 返回的 parallel info 决定等待哪些 CP ranks，而不是单独读取本地 env 推断。

## 10. Current Code Map

核心 ownership 和 L1 pool：

```text
python/sglang/srt/model_executor/model_runner_kv_cache_mixin.py
python/sglang/srt/mem_cache/memory_pool.py
python/sglang/srt/mem_cache/hisparse_memory_pool.py
```

Prefill save 和 compute fetch：

```text
python/sglang/srt/layers/attention/dsa_backend.py
python/sglang/srt/layers/attention/dsa/dsa_indexer.py
python/sglang/srt/layers/attention/flashattention_backend.py
python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py
```

HiCache L1/L2：

```text
python/sglang/srt/mem_cache/memory_pool_host.py
sgl-kernel/csrc/kvcacheio/transfer.cu
sgl-kernel/include/sgl_kernel_ops.h
sgl-kernel/python/sgl_kernel/kvcacheio.py
```

P/D transfer：

```text
python/sglang/srt/disaggregation/base/conn.py
python/sglang/srt/disaggregation/common/conn.py
python/sglang/srt/disaggregation/nixl/conn.py
python/sglang/srt/disaggregation/prefill.py
python/sglang/srt/environ.py
```

## 11. Known Boundaries

当前 compute workspace 是单 KV buffer + 单 INDEXER buffer，不支持跨 layer pipeline prefetch。已有 overlap 是同一层 main KVC fetch 与 indexer/topk compute 的 overlap。

Owner rank 计算 owned layer 时直接使用 resident buffer，同时参与 CP broadcast，让 non-owner rank 能 fetch 到 workspace。

`prefill_layer_ids` 只描述 main-model prefix。draft/MTP suffix 仍依赖原 append 顺序和 CP0-only 发送。

Layer-split 和 all-cp page-slice transfer 互斥。
