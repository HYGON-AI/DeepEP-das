# DeepEP 节点间 BF16 Dispatch Scatter / Combine Gather 使用与测试

## 1. 如何使用

本次修改面向普通高吞吐（Normal）节点间 BF16 前向路径，并支持训练反向所需的路由权重梯度归约。接入时保留路由计算和专家计算，替换专家计算前后的两组操作：

| 位置 | 原调用（Phase 0） | 融合调用 | 数据流 |
| --- | --- | --- | --- |
| 专家计算前 | `dispatch` → SGLang `ep_scatter_no_scale` | `dispatch_scatter`（Phase 1） | 接收端直接将每条有效路由写入对应专家的连续分段 |
| 专家计算后 | SGLang `ep_gather` → `combine` | `combine_gather`（Phase 2） | 按索引读取专家输出，使用前向路由权重加权归约，再将结果送回源 rank |

### 1.1 编译与初始化

在仓库根目录编译。两台机器共用此目录时只编译一次，完成后在两端分别确认实际加载的扩展来自本仓库。

```bash
cd "$(git rev-parse --show-toplevel)" || exit 1
bash build.sh rocshmem BUILD_SHCA=ON
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python3 -c 'import deep_ep; print(deep_ep.deep_ep_cpp.__file__)'
```

下例假设已由 `torchrun` 启动，当前进程已绑定 `LOCAL_RANK`，并已执行 `dist.init_process_group('nccl')`。所有 rank 按相同顺序调用。按最大隐藏维度创建一次 Buffer，多层或多轮复用，退出前调用 `buf.destroy()`，再销毁进程组。

```python
import torch
import torch.distributed as dist
import deep_ep

world = dist.get_world_size()
hidden = 7168
deep_ep.Buffer.set_num_sms(60)
configs = [deep_ep.Buffer.get_dispatch_config(world), deep_ep.Buffer.get_combine_config(world)]
nvl = max(c.get_nvl_buffer_size_hint(hidden * 2, world) for c in configs)
rdma = max(c.get_rdma_buffer_size_hint(hidden * 2, world) for c in configs)
buf = deep_ep.Buffer(dist.group.WORLD, nvl, rdma, num_qps_per_rank=60, explicitly_destroy=True)
```

### 1.2 前向调用示例

输入均为同一张卡上的连续张量：`x` 为 BF16 `[N, H]`，`topk_idx` 为全局专家编号 INT64 `[N, K]`，`topk_weights` 为前向路由权重 FP32 `[N, K]`。`N` 是本 rank 输入 token 数，`H` 是隐藏维度，`K` 是每个 token 选择的专家数。下例用恒等映射代替专家计算，接入模型时替换标注行。

```python
def fused_forward(buf, x, topk_idx, topk_weights, num_experts=256):
    nr, nrd, ne, mask, _ = buf.get_dispatch_layout(topk_idx, num_experts)
    # 首次允许零容量；生产环境可将这两个缓冲区移至函数外复用。
    scatter_x = x.new_empty((0, x.size(1)))
    index = topk_idx.new_empty((0, topk_idx.size(1)), dtype=torch.int32)
    _, ids, weights, counts, handle, event = buf.dispatch_scatter(
        x=x, scatter_x=scatter_x, scatter_output_index=index,
        num_tokens_per_rank=nr, num_tokens_per_rdma_rank=nrd,
        num_tokens_per_expert=ne, is_token_in_rank=mask,
        topk_idx=topk_idx, topk_weights=topk_weights,
        expert_alignment=256, async_finish=True,
    )
    event.current_stream_wait()
    expert_in = scatter_x[:sum(counts)]
    expert_out = expert_in  # 替换为按 counts 分段的专家计算，保持行序，不预乘路由权重。
    y, grad, event = buf.combine_gather(
        x=expert_out, handle=handle, gather_index=index,
        gather_topk_ids=ids, gather_weights=weights, async_finish=True,
    )
    event.current_stream_wait()
    return y  # BF16 [N, H]，已恢复源 token 顺序；此路径 grad 为 None。
```

**接入时的关键约定：**

- **读取 `scatter_x`，不要读第一个返回值 `recv_x`**。节点间融合路径不填充扁平 `recv_x`。`counts` 是本地各专家对齐后的行数列表，`sum(counts)` 包含 padding。复用时容量可能大于本轮所需行数，不能用 `scatter_x.size(0)` 代替本轮行数，也不能假设 padding 数据为零。
- `ids`、`weights`、`index` 均为 `[R, K]`，`R` 是本 rank 接收的 token 数，不是展开行数。`ids` 是本地专家编号，`index` 指向展开行；无效位置的 `ids` / `index` 为 `-1`，`weights` 为 `0`。同一专家内行序不固定，必须使用同一次 dispatch 的 `handle`、索引、编号和权重。不要再次执行 `ep_gather` 或重复乘权重。
- 如需逐行元数据，给 `dispatch_scatter` 额外传入 `scatter_m_indices`（一维 INT32，本地专家编号，padding 为 `-1`）和 `scatter_topk_weights`（一维 FP32，padding 为 `0`）。两者可从零容量开始；后者不是 `combine_gather` 所需的二维 `gather_weights`。
- `async_finish=True` 时，消费结果前在消费流上执行 `event.current_stream_wait()`。最后一次读取完成前不要覆盖或释放相关缓冲区。异步返回不等于消除了主机读取专家计数的同步。

### 1.3 Cached dispatch-scatter 重放

前向 `dispatch_scatter` 返回的 `handle` 可与同一个 `scatter_output_index` 一起复用。cached 调用只发送新的 BF16 payload，并按前向生成的索引写入相同专家展开行：

```python
_, _, _, _, _, event = buf.dispatch_scatter(
    x=new_x, handle=handle,
    scatter_x=scatter_x, scatter_output_index=index,
    async_finish=True,
)
event.current_stream_wait()
# scatter_x 的有效行已替换为 new_x；index、逐行专家编号和逐行路由权重保持原值。
```

重放要求源 token 数和路由布局与前向一致，不再传 `topk_idx/topk_weights`。 cached 返回的 `ids`、`weights`、`counts` 和 `handle` 均为 `None`，继续使用前向返回的这四项结果。不要传 `scatter_m_indices` 或 `scatter_topk_weights`：它们由前向固定，重放不会清零或重写。`scatter_x` 和 `index` 也不会扩容，因此重放缓冲区的形状和容量必须与前向完成后的形状一致。若仍需前向的专家输出，请先保存或完成相应计算，再用同一块 `scatter_x` 重放。

### 1.4 路由权重梯度（训练反向）

`combine_gather` 可通过 `topk_weights` 接收**已经按专家展开行计算好的** FP32 梯度，形状为 `[expert_out.size(0)]`，行序必须与 `scatter_x` / `scatter_topk_weights` 一致：

```python
y, weight_grad, event = buf.combine_gather(
    expert_out, handle, index, ids, weights,
    topk_weights=expert_weight_grad, async_finish=True,
)
event.current_stream_wait()
# weight_grad: FP32 [N, K]，已按源 token 和原始 top-k 位置归约。
```

无效路由对应的梯度返回 `0`。该接口只负责跨 rank 传输和归约路由权重梯度，不会从输出梯度自动计算逐行点积，也不是完整的 `torch.autograd.Function`；专家输出和输入激活的反向仍需由训练代码按原计算图组织。

### 1.5 固定容量 overflow

给非 cached `dispatch_scatter` 传 `drop_on_overflow=True` 后，`scatter_x.size(0)` 表示固定容量，kernel 不再扩容 `scatter_x`、`scatter_m_indices` 或 `scatter_topk_weights`；后两者若传入，长度必须至少覆盖该容量。`scatter_output_index` 仍会按实际接收 token 数调整。专家块按本地专家顺序分配，返回的 `counts[e]` 是截断后实际保留的 alignment 整数倍行数，而不是截断前需求。

可同时传入 INT32 `[4, num_local_experts]` 的 `scatter_stats`，四行依次是专家块首行、保留的有效 token 数、实际保留的 aligned rows、截断前的 aligned required rows。容量不足的丢弃路由保持专家 ID，但其 `scatter_output_index=-1`、接收权重为 `0`，不写 payload 或逐行元数据；后续 `combine_gather` 跳过该路由，其权重梯度为 `0`，其余路由权重不做归一化。cached 重放可沿用前向的 overflow 参数和统计 buffer，但只重写保留行 payload，不重新分配容量、重算统计或修改任何路由元数据。

### 1.6 支持范围

- 节点间 Dispatch 支持非缓存 BF16、上述 cached scatter 重放和 `drop_on_overflow` 固定容量模式，默认使用主机端专家计数；overflow 可输出 `scatter_stats`。融合路径不支持 FP8/scale 或 CUDA 计数输出。cached 重放只替换 payload，沿用前向丢弃标记，不重算路由、不调整缓冲区，也不返回新的通信 handle。
- 图回放模式下，非缓存 Dispatch 需传入 top-k ID 和权重。`num_worst_tokens` 必须同时覆盖本 rank 最终接收的 token 数和中转的 RDMA token 数；每个 rank 至多发送 `N` 个 token 时可取 `N * world`。此时返回的专家计数列表为空，`scatter_output_index` 至少预分配 `[num_worst_tokens, K]`，无溢出丢弃时 `scatter_x` 至少需要 `num_worst_tokens * K + num_local_experts * (expert_alignment - 1)` 行。
- 节点间 Combine 支持 BF16 前向、上述路由权重梯度及调用方指定 `out` / `out_topk_weights`，不支持 bias。前向权重传给 `gather_weights`；逐行权重梯度传给 `topk_weights`，二者不能混用。
- 专家总数需能被 EP 整除，每 rank 最多 64 个专家；`1 ≤ K ≤ 64` 且 `min(K, RDMA rank 数) ≤ 8`。这些是接口约束，不表示所有组合都已验证。下述对照脚本另要求 `K ≤ 8`、`H` 为 1024 的正整数倍，使用 256 行对齐。

## 2. 如何复测

使用 [tests/test_internode_scatter_gather.py](tests/test_internode_scatter_gather.py)。两台机器各 8 卡，分别设置 `NODE_RANK=0` 和 `NODE_RANK=1`，两端的 `MASTER_ADDR` 均设为节点 0 可达的地址。测试依赖 PyTorch、编译后的 DeepEP 和 SGLang（实测 0.5.12）。启动前在**两台宿主机**检查其他训练、通信任务及端口占用，再在容器中检查卡利用率和显存。仅查看容器内进程可能漏掉其他容器的任务。

### 2.1 双机启动

按第 1.1 节编译，然后在两个节点分别设置环境变量。网卡和拓扑文件必须与实际设备匹配。

```bash
cd "$(git rev-parse --show-toplevel)" || exit 1
: "${NODE_RANK:?请设置节点编号 0 或 1}" "${MASTER_ADDR:?请设置节点 0 的地址}"
export PYTHONPATH="$PWD:${PYTHONPATH:-}" OMP_NUM_THREADS=1
export HSA_USE_SVM=0 HSA_FORCE_FINE_GRAIN_PCIE=1 ROCSHMEM_GDR_DISABLE_XDP=1
export ROCSHMEM_BACKEND=gda ROCSHMEM_GDA_PROVIDER=shca
# 按各节点的实际网卡及拓扑配置：
export ROCSHMEM_ALLOWED_IBV_DEVICES="${ROCSHMEM_ALLOWED_IBV_DEVICES:?请设置 RDMA 网卡列表}"
export ROCSHMEM_TOPO_FILE_FORCE="${ROCSHMEM_TOPO_FILE_FORCE:?请设置本机拓扑文件路径}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:?请设置通信网卡}" GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:?请设置 Gloo 网卡}" NCCL_IB_DISABLE=1
unset DEEP_EP_NORMAL_MNVL ROCSHMEM_IPC_MNVL
```

在上述各自的 shell 中启动。`NCCL_IB_DISABLE=1` 作用于 PyTorch 进程组，不关闭 DeepEP 的 rocSHMEM GDA 数据通路。不要加 `--intranode-smoke`，该选项仅用于单机检查。

```bash
run_ep16() {
  local port=$1
  shift
  timeout -k 20s 260s torchrun --nnodes=2 --nproc-per-node=8 \
    --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$port" \
    tests/test_internode_scatter_gather.py "$@"
}
run_ep16 30402 --num-tokens 128 --hidden 1024 --iters 5
# 两端通过后再执行：
run_ep16 30403 --num-tokens 4096 --hidden 7168 --num-topk 8 --num-experts 256 --iters 50
```

**通过标准**：两端退出码均为 0；rank 0 输出 `[INTERNODE RDMA] PASS unfused vs fused EP=16`，并打印非融合及融合两组 P50/P95。脚本检查实际 RDMA rank 数为 2。若超时，先查两端最早的异常、网卡拓扑和本次任务的残留进程，确认清理后换空闲端口重试。不要终止他人的任务。

### 2.2 专项检查

两端使用同一组参数，依次运行。`--cuda-graph` 会改变路由并重放普通、融合和固定容量溢出三种路径；`--skip-benchmark` 不运行性能测试。

```bash
run_ep16 30404 --num-tokens 128 --hidden 1024 --mask-routes --skip-benchmark
run_ep16 30405 --num-tokens 128 --hidden 1024 --overflow --skip-benchmark
run_ep16 30406 --num-tokens 128 --hidden 1024 --cuda-graph --skip-benchmark
```

- Scatter：检查有效索引所属专家区间、唯一性、无效槽位、展开数据、逐行元数据与 padding 标记；不要求专家内原子分配的行序相同。
- Gather / Combine：按全局专家编号施加不同缩放以区分专家贡献，检查加权结果和回到源 rank 后的最终输出；使用非恒定的逐行梯度与非融合 combine 对照，检查路由权重梯度的形状、dtype 和归约值；覆盖零容量扩容、异步等待及计时阶段的缓冲区复用。
- Cached replay 先将有效行清零再重放原 payload，随后重放取反 payload 并恢复原数据；每轮都逐位检查目标行，并确认 `scatter_output_index`、`scatter_m_indices` 和 `scatter_topk_weights` 不变，同时检查 cached 返回值约定。
- Overflow 对照各 rank 独立构造的保留/丢弃参考，覆盖固定容量、统计、可选逐行元数据、cached replay、combine 前向和权重梯度；容量充足时要求所有有效路由均被保留。
- 可选 `--mask-routes` 覆盖无效路由和无有效路由的 token，并检查其权重梯度为零；`--skip-benchmark` 可只运行正确性检查。

测试使用可精确表示的 BF16 输入和权重，按 `rtol=0, atol=0` 比较。通过不意味着任意真实模型输入都逐位相等；其他 TopK、极端倾斜、空接收 rank、更多节点或真实专家 GEMM 需要单独验证。
