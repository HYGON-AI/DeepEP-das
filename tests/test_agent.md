# DeepEP 测试 Agent 手册（test_agent.md）

本文档是给「测试 Agent（人或 Claude）」用的执行手册：按场景列出**该跑什么、设什么环境变量、预期什么、失败了先查什么**。
覆盖：普通节点、超节点（MNVL）、XDP、分层（layered）、各类网卡（mlx5 / shca / xsc / bnxt）、环境变量用法与负向用例。

> 来源说明：命令与环境变量语义来自仓库代码（`deep_ep/buffer.py`、`csrc/deep_ep.cu`、`tests/run_*.sh`）、`tests/readme`、`CLAUDE_CHANGES.md` 以及项目记忆。
> 性能数字是**参考值**（特定集群、特定日期），不是通过/失败判据。判据以「脚本退出码 0 + 正确性断言全过」为准。
> 本文档整理时未在硬件上逐条执行；标注「待验证」的条目请先小规模试跑再纳入回归。标注「已实测」的条目是 2026-11-02 在 pod7（40 卡超节点，SHCA，`xdp_size=15`）上跑过的。

---

## 0. Agent 执行规则（先读）

1. **回复用中文。**
2. **共享集群先查再跑**：启动任何占 GPU / 端口的任务前，先 `ps` 确认没有他人的 `torchrun` / `test_*.py` / `pretrain_gpt` / `run_*.sh`，并确认 `MASTER_PORT` 未被占用。
3. **只杀自己启动的进程**：启动时记录 PID，用精确 PID 或 `pkill -P <pid>` 清理。**禁止**使用 `ps -e ... --ppid` 之类会选中全部进程的写法（曾因此误杀整个容器）。
4. **残留进程**：`timeout` 只会杀 torchrun，`spawn_main` 子进程可能残留并让 GPU 一直 100%，下一次会报 `failed to import internode buffer`。worker 的命令行是 `python -c "from multiprocessing.spawn import spawn_main ..."`，**不含 `test_low_latency.py`**，所以 `pkill -f test_low_latency.py`、`ps | grep test_low_latency` 都找不到它们；要用 `ps -eo pid,etime,args | grep spawn_main` 查。清理时只处理**自己容器里、自己 torchrun 的子进程**，先 `ps` 确认归属（看启动时间）再杀，确认 GPU 利用率回到 0 再起下一轮。
5. **多机一致性**：多机场景每台机器必须同容器、同代码、同一组环境变量、同一个 `MASTER_ADDR/MASTER_PORT`；任一台起不来时，先清掉所有机器上的残留进程并**换一个 MASTER_PORT** 再重试。
6. **一次只改一个变量**：对比实验（XDP 开/关、分层开/关）其余变量必须完全一致，并各跑至少 3 次（挂死类问题是偶发的，曾出现 7 次里 1 次 combine 卡死）。
7. **不要修改源码来「让测试通过」**：测试失败要先走第 11 节的排查表，定位到层（环境 / 驱动 / rocSHMEM / DeepEP / 框架）再汇报。
8. **每个场景跑完记录**第 13 节的结果模板。

---

## 1. 测试入口一览

| 脚本 | 用途 | 典型启动方式 |
|---|---|---|
| `test_intranode.py` | 高吞吐（norm）单机 / 超节点 MNVL | `python test_intranode.py`；超节点用 torchrun |
| `test_internode.py` | 高吞吐（norm）多机 RDMA | `run_test.sh <rank> norm` |
| `test_low_latency.py` | 低延迟（LL）单机 / 多机 / 超节点 | `python`；`run_test.sh <rank> lowl`；`run_super_node.sh` |
| `test_low_latency_unbalanced_token.py` | LL 非均衡 token（默认 3 token、hidden 4096、192 专家） | 同 LL |
| `test_mnvl_dispatch_scatter.py` | NORMAL MNVL 融合 scatter 传输回归（无需模型权重） | `DEEP_EP_NORMAL_MNVL=1 torchrun ... test_mnvl_dispatch_scatter.py` |
| `run_test.sh` | 普通多机（每机 8 卡） | `bash run_test.sh [nnodes] <node-rank> <lowl\|norm>` |
| `run_super_node.sh` | 超节点（每机 4 卡） | `bash run_super_node.sh [nnodes] <node-rank> <lowl\|lowl_multi\|norm>` |

常用参数：

| 脚本 | 参数 |
|---|---|
| `test_low_latency.py` | `--num-processes`（默认 8，**超节点每机 4 卡要写 4**）、`--num-tokens 128`、`--hidden 7168`、`--num-topk 8`、`--num-experts 288`、`--pressure-test`、`--shrink-test`、`--use-logfmt`、`--enable-combine-overlap`、`--disable-nvlink`、`--allow-mnnvl` |
| `test_intranode.py` | `--num-processes`、`--num-tokens 4096`、`--hidden 7168`、`--num-topk 8`、`--num-experts 256` |
| `test_internode.py` | 同上 + `--num-topk-groups`（默认 `min(WORLD_SIZE,4)`）、`--pressure-test-mode 0/1/2`、`--test-ll-compatibility` |
| `test_mnvl_dispatch_scatter.py` | `--local-experts {22,23}`、`--delay-cycles` |

> 注：`test_intranode.py` 的 `test_loop` 里 `test_ll_compatibility` 写死为 `False`，不会跑 LL 兼容分支；要测 norm+LL 兼容用 `test_internode.py --test-ll-compatibility`。

---

## 2. 环境变量速查

### 2.1 分布式 / 通用

| 变量 | 用法 | 场景 |
|---|---|---|
| `MASTER_ADDR` / `MASTER_PORT` | node-rank 0 的 IP 与空闲端口。`run_super_node.sh` 默认 `127.0.0.1:12345`，`run_test.sh` 写死 `127.0.0.1:1234`，**换集群必须改** | 所有多机 |
| `WORLD_SIZE` / `RANK` / `LOCAL_RANK` | torchrun 自动设置，`tests/utils.py` 的 `init_dist` 与 `test_internode.py` 读取 | 不要手设 |
| `NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` | 控制面网卡名。`run_super_node.sh` 默认 `em2`，p7 节点要 `eno2` | 超节点换机器 |
| `NCCL_IB_DISABLE=1` | 关闭 NCCL 的 IB，避免与 rocSHMEM 抢网卡 | 超节点脚本已设 |
| `HIP_VISIBLE_DEVICES` | 限定可见 GPU，如 `0,1,2,3` | 单机少卡、隔离他人任务 |
| `HIP_BUFFER_EXTRA_SIZE=0` | 超节点脚本已设 | 超节点 |
| `PYTHONPATH=$(pwd)/..` | 未 `pip install` deep_ep 时用源码目录 | 开发调试 |
| `ROCM_PATH` | 编译（`setup.py`）定位 ROCm | 编译 |

### 2.2 rocSHMEM 后端 / 拓扑 / 网卡

| 变量 | 用法 | 场景 |
|---|---|---|
| `ROCSHMEM_BACKEND` | `ipc` / `gda`。`Buffer` 自动逻辑：`group_size<=8` 且未设 → `ipc`（并断言不能开分层）；MNVL 下 `group_size<=MNVL_NPES` → **强制** `ipc`，否则 `setdefault("gda")` | 纯 GDA 对照实验**必须显式设 `gda`**，否则 ≤8 卡自动走 ipc |
| `ROCSHMEM_GDA_PROVIDER` | `shca` / `mlx5` / `xsc`（`BUILD_ALL_NIC=ON` 的包靠它运行时选） | 多网卡包、超节点 shca |
| `ROCSHMEM_ALLOWED_IBV_DEVICES` | 网卡白名单，如 `mlx5_2,...,mlx5_9` / `shca_0,...,shca_3` | 指定网卡、校准指纹也会读它 |
| `ROCSHMEM_TOPO_FILE_FORCE` | 拓扑文件路径，每行 `<GPU PCI> <网卡名> <编号>` | GPU-网卡亲和性不对、换集群 |
| `ROCSHMEM_IB_GID_INDEX` | RoCE 的 GID 索引（mlx5 RoCE 常用 0；xsc 用 5） | `modify_qp RTR` 报 EINVAL / ETIMEDOUT |
| `ROCSHMEM_IB_SL` | 服务等级（xsc 默认 sl=0） | xsc |
| `ROCSHMEM_GDA_RAIL_ONLY=1` | RTR/RTS 只连同 local index 的对端，用于**多轨隔离组网**（xsc 8 轨；shca 双轨） | LL 在 RTR 超时 / `clean_low_latency_buffer` 卡死 |
| `ROCSHMEM_HEAP_SIZE` | 对称堆大小，必须大于 `num_rdma_bytes`；常用 `3737418240`。**注意**：`num_rdma_bytes>0` 时 `Buffer` 会覆盖该值 | 单机 LL 手跑 |
| `ROCSHMEM_GDA_NUM_QPS_DEFAULT_CTX` / `ROCSHMEM_MAX_NUM_CONTEXTS` | `Buffer` 会按 `num_qps_per_rank*group_size`、`max(32,num_sms)` **覆盖**；想加大 QP 数用 `ROCSHMEM_GDA_NUM_QPS_PER_PE_DEFAULT_CTX`（取 max） | QP 数不足 / xsc 的 QP 过多（见 §5 B3） |
| `ROCSHMEM_IPC_MNVL=1` | 开启超节点 fabric 直连（IPC MNVL） | 超节点 |
| `ROCSHMEM_IPC_MNVL_NPES` | 每个 IPC 组的卡数，rocSHMEM（`ipc_policy.cpp`）和 C++（`deep_ep.cu::get_layered_nvl_peers`）都只接受 **4/16/32/40**，默认 32。同时是分层 LL 的组宽。加新宽度（如 20）要两处一起改并重编 | 超节点规模 |
| `DEEP_EP_DEVICE_TO_HCA_MAPPING` | **duSHMEM 后端**专用，`0:mlx5_2:1,1:mlx5_3:1,...` | duSHMEM |
| `DUSHMEM_*` | `Buffer` 内部自动设置，不要手设 | duSHMEM |

### 2.3 XDP / HDP

| 变量 | 用法 | 场景 |
|---|---|---|
| `ROCSHMEM_GDR_DISABLE_XDP=1` | 关闭 XDP 读写分离。仅当驱动 `xdp_size>0`（即 XDP 实际可用）时才有意义；`xdp_size=0` 时是 no-op。`run_super_node.sh` **已不再 export 它**，所以 `lowl`/`norm`/`lowl_multi` 默认都开 XDP；要关需在 `docker exec -e` 或命令前显式设 | XDP 开/关对照、怀疑 XDP 引起挂死 |
| `ROCSHMEM_GDR_DISABLE_HDP=1` | 关闭 HDP 堆（需 `xdp_size>0`） | 零改码验证「send_buffer 放 HDP 堆」假设（BNXT norm） |
| `ROCSHMEM_DISABLE_HDP_FLUSH` | **保持 unset 或 =0**（doorbell 前刷 `gpuHdpReg`）。项目结论：不要往这个方向调试 | 无，仅需知道不要动 |

驱动侧：`/sys/module/hycu/parameters/xdp_size`（0 = 关；13~15 = 开）。打开：`hy-smi --setdriverparams "xdp_size=15" && hy-smi --setextendbw 3 && hy-smi --loaddriver`（需宿主机权限，容器内通常没有）。

### 2.4 DeepEP 行为开关

| 变量 | 取值 | 用法 / 场景 |
|---|---|---|
| `DEEP_EP_NORMAL_MNVL` | bool | 超节点高吞吐。`num_ranks` 必须 ∈ {2,4,8,16,32,40}；非 LL 时 `num_rdma_bytes` 被置 0（`rdma_rank=0, nvl_rank=rank`）；与 LL 同开且未设 `ROCSHMEM_IPC_MNVL` 时自动设为 1 |
| `DEEPEP_ENABLE_LL_LAYERED_OPT` | bool | LL 分层优化。`group_size<=8` 时被忽略；与 `enable_shrink` 冲突（自动关 shrink 并报 ERROR）；`run_test.sh` 默认开。`ROCSHMEM_IPC_MNVL=1` 时组宽 = `ROCSHMEM_IPC_MNVL_NPES`，必须有 ≥2 组（总卡数 ≤ NPES 时 Buffer 断言 `layered low-latency requires more than one IPC peer group`，`run_super_node.sh` 会自动 unset） |
| `DEEPEP_LL_LAYERED_OPT_TOKEN_NUMS_THRESHOLD` | int，默认 0 | token 数达到该值才启用分层；0 = 全部启用 |
| `DEEPEP_ENABLE_LL_LAYERED_DEVELOP` | bool | 统一硬件代价模型后端（adaptive）。**同时开 OPT 时 OPT 优先**（回退为 `explicit_layered_opt_conflict_fallback`）。只支持 8 卡一组，MNVL 多组（组宽 ≠ 8）下会断言，`run_super_node.sh lowl_multi` 会 unset |
| `DEEPEP_LL_LAYERED_DEVELOP_MIN_TOKENS` | uint，默认 10 | Develop 的最小 token 准入阈值；非法值回落默认 |
| `DEEPEP_STORE_ONLY_BARRIER` | 非空且非 `0` 即开 | `barrier_block` 只用 store 协议，避开某些平台组间会丢的远端 P2P atomic（前4/后4 跨组仅 PCIe 的机器） |
| `DEEPEP_CPU_TIMEOUT_SECS` | int | 覆盖 CPU 侧等待超时，排查挂死时可调大/调小 |
| `DEEPEP_NO_RDMA_ATOMIC` | 编译宏 | xsc 无 RDMA atomic，`BUILD_XSC=ON` 自动加；`BUILD_ALL_NIC=ON` 改为运行时判断 |

布尔值解析规则（Python `_get_env_bool` 与 C++ 一致）：`1/true/t/yes/y/on` 为真；`0/false/f/no/n/off/空串` 为假；**其它值抛 `ValueError`**（C++ 侧会 `EP_HOST_ASSERT`）。

### 2.5 校准（calibration）

LL 分层 Develop 的代价模型靠硬件校准缓存。

| 变量 | 用法 |
|---|---|
| `DEEPEP_CALIBRATION_DISABLE` | 非空非 `0` 即关闭校准（全局取保守值，`source=disabled-global`） |
| `DEEPEP_CALIBRATION_FORCE` | 非空非 `0` 即忽略缓存强制重测 |
| `DEEPEP_CALIBRATION_DIR` | 缓存目录；`auto`（默认）依次尝试包内 `.calibration`、`$XDG_CACHE_HOME/deepep`、`~/.cache/deepep` |
| `DEEPEP_CALIBRATION_{VALID,PLAN_LAUNCH_US,PACK_GBPS,SCATTER_GBPS,RDMA_FIXED_US,RDMA_GBPS,NOTIFY_US,UNCERTAINTY_US,SHADOW_*}` | **校准结果由 Python 写入再供 kernel 读取，不要手设** |

缓存指纹包含：机器 id、GPU 型号、CU 数、group_size、拓扑文件 sha256、`xdp_size`、`DISABLE_XDP/HDP`、网卡固件/状态。**换 XDP 开关、换拓扑文件、换网卡后缓存自动失效**。

### 2.6 仅测试用（需双保险）

| 变量 | 用法 |
|---|---|
| `DEEPEP_TEST_ALLOW_FORCE_ROUTE_MODE=1` | 解锁下面几个强制路由开关；不设则它们会报错 |
| `DEEPEP_TEST_FORCE_ROUTE_MODE` | 只允许 `DEVELOP_ADAPTIVE`（或其数值 5）；要求 `DEVELOP=1` 且 `OPT=0` |
| `DEEPEP_TEST_FORCE_COMBINE_LAYERED_OPT` | 强制 combine 走 LAYERED_OPT |
| `DEEPEP_TEST_FORCE_DISPATCH_ADAPTIVE` / `DEEPEP_TEST_FORCE_DISPATCH_COMPACT` | 强制 dispatch 走 adaptive / compact（compact 依赖 adaptive） |
| `DEEPEP_TEST_LL_ROUTE_TELEMETRY=1` | 打印 `DEEPEP_LL_ROUTE selected_mode=... reason=...`，验证实际选了哪条路由 |
| `DEEPEP_TEST_LL_PEER_LAYOUT_TELEMETRY` | peer 布局遥测，kernel 内打印 `DEEPEP_LL_STAGE_ROUTE ...` |

### 2.7 编译期（`build.sh`）

| 选项 | 说明 |
|---|---|
| `./build.sh rocshmem` | rocSHMEM + mlx5（默认） |
| `BUILD_SHCA=ON` | 天龙 shca（u17）；`OFF` 时编 mlx5/shca 的 u16 lid 版本。容器里要有 `/usr/include/infiniband/shca_dv.h`、`shca_types.h`，部分镜像没有，需先拷进去 |
| `BUILD_XSC=ON` | 云脉 MS200s（xscale），无 RDMA atomic，自动加 `-DDEEPEP_NO_RDMA_ATOMIC` |
| `BUILD_BNXT=ON` | 博通 bnxt。**必须**同时 `ROCM_DISABLE_MULTIQP=ON`（多 QP 的 `_dp` 路径对 BNXT 未实现，会 `assert(false)` core dump） |
| `BUILD_ALL_NIC=ON` | mlx5 + shca(u16) + xsc 一个包，运行时靠 `ROCSHMEM_GDA_PROVIDER` 选；**不可**与上面三个 `BUILD_*` 同时用 |
| `ROCM_DISABLE_CTX=ON` / `ROCM_DISABLE_MULTIQP=ON` | 关 context / 关多 QP（调试用；注意 `MULTIQP=ON` 是「关」多 QP，语义易记反） |
| `DEEPEP_GPU_TARGET="gfx936;gfx938"` | 指定 GPU 架构，分隔符 `; , 空格` |
| `./build.sh dushmem` | duSHMEM 后端 |

远程编译要放后台，避免 ssh 断开把编译带掉、日志变空：

```bash
docker exec -d <容器> bash -lc "cd <repo> && bash build.sh rocshmem BUILD_SHCA=ON > build.log 2>&1; echo BUILD_EXIT=\$? >> build.log"
# 之后轮询 build.log 直到出现 BUILD_EXIT=，并确认 deep_ep/deep_ep_cpp*.so 时间戳更新
```

---

## 3. 环境自检（所有场景的前置）

在第一次跑或换集群后执行：

```bash
bash ../check_deepep_env.sh          # ACS / XDP / RDMA 端口 / ibv_devinfo 等
cat /sys/module/hycu/parameters/xdp_size   # 0=XDP 关；13~15=开
ibv_devinfo | grep -E "hca_id|state|link_layer"
hy-smi --showbus                     # 取 GPU PCI 地址写 topo.config
```

| 检查项 | 通过判据 | 不通过时 |
|---|---|---|
| PCIe ACS UpstreamFwd | **必须开**（关了会导致 GPU P2P 读错数据 → LL 输出乱码）。privileged 容器内可 `setpci` 打开，重启失效 | 先开 ACS，不要先改 DeepEP 代码 |
| `xdp_size` | 与计划的 XDP 场景一致 | 见 §7 |
| RDMA 端口状态 | `PORT_ACTIVE` | 查线缆/交换机 |
| GPU-网卡亲和 | 每张 GPU 与其网卡在同一 root complex | 写正确的 `topo.config`；shca 跨根曾触发 `WQ_CATAS_ERROR` |
| 残留进程 | `ps` 无他人 `torchrun/test_*` | 按 §0 处理 |

---

## 4. 场景 A：普通节点（每机 8 卡，8 卡一个 NVL 域）

### A1 单机高吞吐（节点内）

```bash
cd tests
python test_intranode.py                       # 默认 8 进程
python test_intranode.py --num-processes 4     # 4 卡机器
```
- 预期：dispatch / combine 的正确性断言全过，输出带宽（参考：8 卡 NVL 约 120 GB/s 量级）。
- 环境变量：无需特别设置；`ROCSHMEM_BACKEND` 在 ≤8 卡自动为 `ipc`。

### A2 单机低延迟

```bash
python test_low_latency.py
python test_low_latency.py --num-processes 4 --num-experts 256
```
- 预期：dispatch / combine 数值比对通过。（参考：8 卡 dispatch ~105us、combine ~187us）
- 变体（逐个加跑）：`--use-logfmt`、`--enable-combine-overlap`、`--pressure-test`、`--shrink-test`、`--disable-nvlink`。
- 非均衡 token：`python test_low_latency_unbalanced_token.py`。

### A3 两机高吞吐（RDMA）

```bash
# 两台机器各执行一次；先改 run_test.sh 里的 --master-addr
bash run_test.sh 0 norm      # 机器 A
bash run_test.sh 1 norm      # 机器 B
```
- 参考（4096 token、hidden 7168、EP16、mlx5）：dispatch RDMA ~34 GB/s、NVL ~113 GB/s。
- 变体：`test_internode.py --pressure-test-mode 1|2`；`--test-ll-compatibility`（norm 与 LL 混用 buffer，xsc 场景曾因此暴露 `clean_low_latency_buffer` 问题）。

### A4 两机低延迟

```bash
bash run_test.sh 0 lowl
bash run_test.sh 1 lowl
```
- `run_test.sh` 默认 `DEEPEP_ENABLE_LL_LAYERED_OPT=1`（见 §8 分层场景）。想测**不分层**基线：`DEEPEP_ENABLE_LL_LAYERED_OPT=0 bash run_test.sh ...` 无效——脚本内是 `export ...=1`，会覆盖外部值，需先编辑脚本或注释该行。
- 参考（EP16、mlx5 IB）：dispatch ~122us、combine ~241us。

### A5 多机规模

```bash
bash run_test.sh 4 <0..3> norm       # 4 机 EP32
bash run_test.sh 4 <0..3> lowl
```
- 检查 `--num-experts` 能被总卡数整除；`num_qps_per_rank` 随专家数变化。

### A6 `HIP_VISIBLE_DEVICES` 子集

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 python test_low_latency.py --num-processes 4
```
- 用于在被他人占用部分 GPU 的节点上跑；确认 `--num-processes` 与可见卡数一致，否则 `init_dist` 报错。

---

## 5. 场景 B：不同网卡

### B1 mlx5（Mellanox，IB 或 RoCE）

```bash
./build.sh rocshmem
export ROCSHMEM_ALLOWED_IBV_DEVICES=mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9
export ROCSHMEM_TOPO_FILE_FORCE=topo.config
export ROCSHMEM_HEAP_SIZE=3737418240
# RoCE 才需要：
# export ROCSHMEM_IB_GID_INDEX=0
```
- 跑 A3 / A4。RoCE 下 GID 选错的典型症状是 `modify_qp RTR ETIMEDOUT(110)`。

### B2 shca（天龙，4 网卡，8 卡）

```bash
./build.sh rocshmem BUILD_SHCA=ON
export ROCSHMEM_ALLOWED_IBV_DEVICES=shca_0,shca_1,shca_2,shca_3
export ROCSHMEM_TOPO_FILE_FORCE=topo.config
```
- **双轨**组网（NIC0↔NIC3、NIC1↔NIC2）：LL 若不设 `ROCSHMEM_GDA_RAIL_ONLY=1` 会在 `clean_low_latency_buffer` 的 world barrier 卡死（此时没有 RTR 110 报错）。
- 单机 shca 回环测试只能用「与网卡同 root complex 的 GPU」；跨根会触发 `WQ_CATAS_ERROR`。

### B3 xsc（云脉 MS200s，8 卡 × 8 网卡，8 轨隔离）

```bash
./build.sh rocshmem BUILD_XSC=ON
export ROCSHMEM_IB_GID_INDEX=5
export ROCSHMEM_GDA_RAIL_ONLY=1       # LL 必须；HT 可有可无
```
- **HT 必须 `num_sms=24`**：`num_sms=60` 会产生约 1082 个 QP/进程，`xscdv_devx_create_qp` 报 `Input/output error`。
- LL 路径靠「加法改写成写」，只在目标预清零且单写者的位置正确；新增 atomic 点前必须复核。
- 适配细节见仓库根目录 `DeepEP_XSC_MS200s适配.md`。

### B4 bnxt（博通）

```bash
./build.sh rocshmem BUILD_BNXT=ON ROCM_DISABLE_MULTIQP=ON
```
- 不加 `ROCM_DISABLE_MULTIQP=ON` → LL / HT 都会 core dump（预期失败，作为**负向用例** N7）。
- HT（norm）当前有 VMFault / 卡死的未结案问题，**不要把 bnxt norm 当稳定回归项**；跑到时记录 CQ status 打印码。

### B5 多网卡单包（`BUILD_ALL_NIC=ON`）

```bash
./build.sh rocshmem BUILD_ALL_NIC=ON
ROCSHMEM_GDA_PROVIDER=shca  bash run_test.sh ...
ROCSHMEM_GDA_PROVIDER=xsc   bash run_test.sh ...
ROCSHMEM_GDA_PROVIDER=mlx5  bash run_test.sh ...
```
- 同一个包分别用三个 provider 跑通；provider 与实际网卡不匹配时应在 `rocshmem_init` 就报错，而不是跑到一半挂死。

---

## 6. 场景 C：超节点（MNVL）

超节点：节点内每机 4 卡，超节点内卡之间走 fabric 显存直连（`ROCSHMEM_IPC_MNVL`），超节点之间只能走 shca RDMA（GDA）。`run_super_node.sh` 每机一个 torchrun（`--nproc-per-node=1 --num-processes 4`）。

### 前置

```bash
cd tests
export MASTER_ADDR=<node-rank 0 的 IP> MASTER_PORT=<空闲端口>
export NCCL_SOCKET_IFNAME=eno2 GLOO_SOCKET_IFNAME=eno2     # p7 节点；默认 em2
export PYTHONPATH=$(pwd)/..                                # 没装 deep_ep 包时
```
- node-rank 必须**按超节点连续编号**（超节点 A 的机器在前，B 在后）。

### C1 单超节点低延迟（全 fabric，ipc 后端）

```bash
bash run_super_node.sh 8 <0..7> lowl      # EP32
# 等价写法（已实测）：lowl_multi 下总卡数 ≤ MNVL_NPES 时自动走单组、unset 分层
MNVL_NPES=32 bash run_super_node.sh 8 <0..7> lowl_multi
```
- 预期：脚本设 `ROCSHMEM_IPC_MNVL=1`，后端为 ipc；LL 正确性全过。
- 参考（已实测，pod7 EP32，256 专家）：Dispatch+Combine 58.6 GB/s / 376 us（dispatch 63 GB/s / 119 us，combine 75 GB/s / 195 us）。XDP 开或关结果一样（58.7 vs 58.6），这一项也是 MNVL+XDP 改动的回归检查。

### C2 单超节点高吞吐

```bash
bash run_super_node.sh 8 <0..7> norm      # EP32，256 专家
bash run_super_node.sh 10 <0..9> norm     # EP40，脚本自动把专家数设为 320
```
- 脚本设 `DEEP_EP_NORMAL_MNVL=1`；`NUM_EXPERTS` 必须整除总卡数。
- EP32 曾因 `Buffer::total_bytes` 32 位溢出导致 `recv_topk_idx.eq(i).sum() == count` 断言失败，2026-10-27 已修复。**若再次出现该断言，视为回归**（`tests/readme` 3.7 里「已知问题」一条已过时）。

### C3 多超节点低延迟（`lowl_multi`）

```bash
# 2 个 32 卡超节点，EP64
bash run_super_node.sh 16 <0..15> lowl_multi

# 一个超节点里的 8 台机器分成 2 个 16 卡组，EP32（已实测：凑不齐两个超节点时用它测多组路径）
MNVL_NPES=16 bash run_super_node.sh 8 <0..7> lowl_multi

# 2 台机器模拟 2 个超节点，EP8
MNVL_NPES=4 bash run_super_node.sh 2 <0|1> lowl_multi
```
- 脚本设置：`ROCSHMEM_IPC_MNVL=1`、`ROCSHMEM_IPC_MNVL_NPES=$MNVL_NPES`、`ROCSHMEM_BACKEND=gda`、`ROCSHMEM_GDA_PROVIDER=shca`、`DEEPEP_ENABLE_LL_LAYERED_OPT=1`；当总卡数 ≤ `MNVL_NPES`（单超节点）时 unset 分层。想测非分层的多组基线，要在容器环境里传 `DEEPEP_ENABLE_LL_LAYERED_OPT=0` 并确认脚本没有把它覆盖成 1（不同版本脚本行为不同，先 `grep LAYERED run_super_node.sh`）。
- 约束：总卡数 ≤ `MNVL_NPES` 或为其整数倍；`NUM_EXPERTS`（默认 256）整除总卡数。
- `MNVL_NPES` 是**每个 IPC 组的卡数**，不必等于物理超节点大小（可以把一个超节点切成多组）；但每组必须是 node-rank 连续的一段，否则 rank 被错误分组。
- 参考（已实测，pod7 EP32，MNVL_NPES=16，每组跨 4 台机器）：

  | 配置 | Dispatch+Combine |
  |---|---|
  | 非分层，Finegrained（旧 rocSHMEM，MNVL 下强制） | 18.3 GB/s，1202 us |
  | 非分层，XDP | 28.8 GB/s，766 us |
  | 分层，Finegrained | 28.9 GB/s，762 us |
  | 分层 + XDP | 32.6 GB/s，675 us（dispatch 各 rank 32–45 GB/s 波动大） |

  多组仍比 C1 纯 fabric 慢约 1.8 倍，瓶颈是 SHCA 网卡同时读写同一 GPU 显存时每方向约 18.5 GB/s 的硬件上限，不是 kernel 问题。
- FP8 容差：`fp8_round_scale=True` 且 EP>32 时容限放宽到 2.5e-3（量化误差，非通信错误），其余 9e-4。

> 注意：`tests/readme` 3.7 写「lowl_multi 下不能开 `DEEPEP_ENABLE_LL_LAYERED_OPT`，脚本里已 unset」——与当前 `run_super_node.sh` 不符（分层已支持任意组宽，脚本对多组是**开启**分层的）。以脚本为准；文档待更新。

### C3b EP40 / EP80（待验证）

| 规模 | 命令 | 状态 |
|---|---|---|
| EP40 单组 | `MNVL_NPES=40 NUM_EXPERTS=320 bash run_super_node.sh 10 <0..9> lowl_multi` | 待验证 |
| EP80 = 2 × 40（两个超节点各 10 台） | `MNVL_NPES=40 NUM_EXPERTS=320 bash run_super_node.sh 20 <0..19> lowl_multi`（分层自动开），另跑一次关分层作对照 | 代码上支持，**未实测** |
| EP40 = 2 × 20（一个超节点模拟两组 40 卡宽之外的路径） | 需先把 20 加进 NPES 白名单（rocSHMEM `ipc_policy.cpp` + `deep_ep.cu`）并重编 | 未做 |

- 专家数**必须**是总卡数的倍数，默认 256 不行，用 320（或 160/640）。
- EP80 需要注意：80 个 GDA PE 下的 QP 数和注册内存；`test_low_latency.py` 里 `num_ranks > 32` 的容差分支；layered launch 要求 SM 数整除专家数且是组数的倍数（320 专家时 64/80 SM 可用）。
- 高吞吐 `DEEP_EP_NORMAL_MNVL` 最多 EP40（rank 数白名单到 40、kernel `num_ranks ≤ 40`），**不支持 EP80**，不要拿 norm 测 EP80。

### C4 纯 GDA 对照（不开 MNVL）

脚本没有此模式，每台机器手动执行：

```bash
export NCCL_IB_DISABLE=1 HIP_BUFFER_EXTRA_SIZE=0 ROCSHMEM_GDR_DISABLE_XDP=1
export ROCSHMEM_BACKEND=gda ROCSHMEM_GDA_PROVIDER=shca
unset ROCSHMEM_IPC_MNVL ROCSHMEM_IPC_MNVL_NPES DEEP_EP_NORMAL_MNVL \
      DEEPEP_ENABLE_LL_LAYERED_OPT DEEPEP_ENABLE_LL_LAYERED_DEVELOP
torchrun --nproc-per-node=1 --nnodes=<n> --node-rank=<r> \
    --master-addr=$MASTER_ADDR --master-port=$MASTER_PORT \
    ./test_low_latency.py --num-processes 4 --num-experts 256
```
- `ROCSHMEM_BACKEND=gda` 必须显式设，否则 ≤8 卡自动走 ipc。
- 同机卡走 IPC P2P，跨机（含同一超节点内的其它机器）走 shca RDMA；用作 C3 的性能对照。

### C5 NORMAL MNVL 融合 scatter 回归

```bash
DEEP_EP_NORMAL_MNVL=1 torchrun --nproc-per-node=4 --nnodes=1 tests/test_mnvl_dispatch_scatter.py
DEEP_EP_NORMAL_MNVL=1 torchrun ... tests/test_mnvl_dispatch_scatter.py --local-experts 22
```
- 覆盖：寄存器/拷贝回退宽度、scales、精确/有界容量、空接收、payload 与 index 独立大小、grow/shrink 复用、两种 stream 分配模式。
- 未设 `DEEP_EP_NORMAL_MNVL=1` 时脚本以 argparse 错误退出（`Set DEEP_EP_NORMAL_MNVL=1 on every node`，退出码 2），**每个节点都要设**；world size 必须 ∈ {2,4,8,16,32}（脚本里的断言，不含 40）。

---

## 7. 场景 D：XDP

背景：`xdp_size>0` 时 rocSHMEM `is_xdp_enabled()` 为真，主 heap 和 IPC/GDA backend 的内部缓冲（wrk_sync 池等）使用 `hipDeviceMallocUncachedXdp` 做读写分离；`xdp_size=0` 时双 heap 都是 `Finegrained`，XDP 不生效。MNVL 下 XDP 显存通过 fabric handle 导出，已实测可用。

确认 XDP **真的**生效要同时满足三条：容器内 `cat /sys/module/hycu/parameters/xdp_size` > 0；容器环境（`docker exec <容器> env`）和启动脚本里都没有 `ROCSHMEM_GDR_DISABLE_XDP`；rocSHMEM 是包含 "support for supernode XDP" 提交的版本。只看环境变量不够。

| ID | 前置 | 命令 | 预期 |
|---|---|---|---|
| D1 | `xdp_size=0` | 任意 LL 测试，分别 `ROCSHMEM_GDR_DISABLE_XDP` 不设 / `=1` | **两次结果无差别**（no-op）。有差别说明前提判断错 |
| D2 | `xdp_size=15`（如 pod7） | `lowl_multi`，**不设** `ROCSHMEM_GDR_DISABLE_XDP`，连跑 ≥3 次 | XDP 生效；EP32（NPES=16）不分层 ~28.8 GB/s（已实测 1 次） |
| D3 | 同 D2 | 同命令但 `ROCSHMEM_GDR_DISABLE_XDP=1` | 退回 Finegrained，应接近旧 rocSHMEM 的 18.3 GB/s（旧代码在 MNVL 下强制 Finegrained，分配方式相同）。修复后的 rocSHMEM 加 `DISABLE_XDP=1` 还没单独跑过，请补测 |
| D4 | 同 D2 | 分层 + XDP，连跑 ≥7 次 | 全部通过，~32.6 GB/s / 675 us。**已实测 7 次中 1 次 combine 卡死，根因未确认**，当时 /public 共享存储在抖动；之后 6 次连续通过。出现卡死时按 §11 检查残留 `spawn_main` 与存储状态再判断 |
| D5 | 任意 | 变更 XDP 开关后再跑分层 Develop | 校准缓存应因指纹变化而重测（`DEEPEP_CALIBRATION_FORCE=1` 可强制） |
| D6 | `xdp_size>0` | `ROCSHMEM_GDR_DISABLE_HDP=1` | 仅用于验证 HDP 堆假设（BNXT norm）；非常规配置 |
| D7 | `xdp_size>0` | C1 单组全 fabric，XDP 开 / 关各跑 ≥2 次 | 已实测无差别（58.7 vs 58.6 GB/s）。用来确认 MNVL+XDP 改动没有破坏纯 IPC 路径 |

**不要做**：`ROCSHMEM_DISABLE_HDP_FLUSH=1` 方向的调试。HDP flush 应保持开启，开/关对「hook=True 乱码」都无影响。

历史修复提示：rocSHMEM `get_malloc_flags()` 原先在 `ipc_mnvl==1` 时强制 Finegrained，导致 `lowl_multi` 下 XDP 设不设无区别；已改为 `xdp_size>0` 时用 `UncachedXdp`。若在 MNVL 下发现 `GDR_DISABLE_XDP` 仍无效，先确认用的是否是修复后的 rocSHMEM。

---

## 8. 场景 E：分层（layered）

分层 LL：节点（或超节点）内先聚合/转发，再走跨节点 RDMA，减少跨节点消息数。

组宽：普通节点为 8；`ROCSHMEM_IPC_MNVL=1` 时为 `ROCSHMEM_IPC_MNVL_NPES`（4/16/32/40，上限 `NUM_MAX_MNNVL_PEERS=40`）。dispatch 时 token 先通过 RDMA 发到目标组里与自己同序号的 rank，再由它经组内 IPC 分发；转发 mask 为 uint64（每组最多 64 卡）。已实测的组宽：8（普通节点）、16（pod7 EP32）；32、40 未在分层下实测。

### E1 开关矩阵（EP≥16，多节点）

| ID | 环境变量 | 预期路由 |
|---|---|---|
| E1a | 都不设 | `LEGACY_ENV`（不分层，全 mesh） |
| E1b | `DEEPEP_ENABLE_LL_LAYERED_OPT=1` | `LAYERED_OPT`，reason=`explicit_layered_opt` |
| E1c | `DEEPEP_ENABLE_LL_LAYERED_DEVELOP=1` | `DEVELOP_ADAPTIVE`（group>8），reason=`cpp_record_limit_auto_develop` |
| E1d | OPT=1 且 DEVELOP=1 | OPT 优先，reason=`explicit_layered_opt_conflict_fallback` |
| E1e | OPT=1，`..._TOKEN_NUMS_THRESHOLD=<N>` | token 数 < N 时不走分层 |

加 `DEEPEP_TEST_LL_ROUTE_TELEMETRY=1` 即可在日志里看到 `DEEPEP_LL_ROUTE selected_mode=... policy_mode=... reason=...` 来核对实际路由，不要只看性能猜。

### E2 正确性与性能对照

```bash
# 不分层基线
unset DEEPEP_ENABLE_LL_LAYERED_OPT  && bash run_test.sh 0 lowl   # 另一台同样
# 分层
export DEEPEP_ENABLE_LL_LAYERED_OPT=1 && bash run_test.sh 0 lowl
```
- 分层模式下测试**本来就会跳过** `fp8_round_scale=False`、zero_copy 和 `src_info` 校验，pass 行数少属正常，不要当作失败。参考：EP32 下每个打印 rank（`rank % 8 == 0`）分层 28 条、非分层 52 条。真正抓精度问题的是 combine 的 `diff` 断言，分层也会检查。
- 参考（pod7 EP32，MNVL_NPES=16）：分层 28.9→32.6 GB/s（~762→675us，开 XDP 前后），不分层 18.3→28.8 GB/s。
- 分层精度回归提示：曾因转发时对同一 header 地址「先整块 int4 拷贝、再单独改 4B weight」产生重叠 store，经 HSL fabric 后写的先落地，weight 变旧值；已修（寄存器里改好 `value.y` 每个 int4 只 store 一次）。**多 EP 分层数值错误**时先查有无重叠 store，不要先往内存序/fence 方向排查。

### E3 Develop / 校准

```bash
export DEEPEP_ENABLE_LL_LAYERED_DEVELOP=1
export DEEPEP_TEST_LL_ROUTE_TELEMETRY=1
export DEEPEP_LL_LAYERED_DEVELOP_MIN_TOKENS=10     # 默认值
```
- 首次运行会做硬件校准并写缓存；第二次应命中缓存（不重测）。
- `DEEPEP_CALIBRATION_DISABLE=1`：应走保守值，日志 `source=disabled-global`。
- `DEEPEP_CALIBRATION_FORCE=1`：忽略缓存强制重测。
- `DEEPEP_CALIBRATION_DIR=/tmp/xxx`：缓存写到指定目录；目录不可写时回落到下一个候选并发出 `RuntimeWarning`。
- 强制路由（仅测试）：
  ```bash
  DEEPEP_TEST_ALLOW_FORCE_ROUTE_MODE=1 DEEPEP_ENABLE_LL_LAYERED_DEVELOP=1 \
  DEEPEP_TEST_FORCE_ROUTE_MODE=DEVELOP_ADAPTIVE DEEPEP_TEST_FORCE_DISPATCH_ADAPTIVE=1 \
  DEEPEP_TEST_FORCE_DISPATCH_COMPACT=1 ...
  ```

### E4 分层的边界

| ID | 条件 | 预期 |
|---|---|---|
| E4a | `group_size<=8` 且 OPT=1 | 被忽略（`is_ll_layered_opt_enabled` 返回 False），退回 ipc 路径，不报错 |
| E4b | `group_size<=8`、未设 `ROCSHMEM_BACKEND`、且分层被判定启用 | 断言 `layered low-latency kernels unsupported with intranode` |
| E4c | OPT=1 + `enable_shrink=True`（`--shrink-test`） | 打印 `not support shrink, disable it`，shrink 被关 |
| E4d | 量化 group size 非 0/128 且走 Develop | 回落 `LAYERED_OPT`（reason=`unsupported_quant_group_size_canonical_dense`） |
| E4e | 前4/后4 跨组仅 PCIe 的机器上走分层 | **风险**：`internode_ll.cu` 分层清 data-ready flag 处 `shmem_get_p2p_ptr` 后无 `==0` 保护，跨组强制 RDMA 时会空指针写。未处理前不要在该机型跑分层 |
| E4f | MNVL 且总卡数 ≤ `ROCSHMEM_IPC_MNVL_NPES`（只有一组）时绕过脚本直接开 OPT=1 | Buffer 断言 `layered low-latency requires more than one IPC peer group` |
| E4g | MNVL 多组（组宽 ≠ 8）+ `DEEPEP_ENABLE_LL_LAYERED_DEVELOP=1` | 断言 `layered_nvl_peers == NUM_MAX_NVL_PEERS`（Develop/adaptive 只支持 8 卡一组） |

---

## 9. 场景 F：跨 NVL 组 P2P（前4/后4）

适用机型：每机 8 卡但拆成「前 4 / 后 4」两个 HSL 组，组间仅 PCIe。

| ID | 命令 | 预期 / 说明 |
|---|---|---|
| F1 | `check_p2p_pairs`（`fine` 模式，看 post 矩阵与 poll 矩阵） | 记录哪些 GPU 对 P2P store / atomic / poll 可见。已知：组间 atomic 不通（GCEA 0x2330），store 通，poll 是否可见待确认 |
| F2 | 每机 4 卡 × 2 机（共 8 卡）跑 LL | 通过 |
| F3 | 每机 8 卡 × 2 机（共 16 卡）跑 LL | 此前卡死；`shmem_wrapper.cuh` 已让跨组 `shmem_get_p2p_ptr` 返回 0 强制走 RDMA，**待验证**。前置：网卡到同节点另一组 GPU 的 loopback 不触发 CATAS |
| F4 | F3 + `DEEPEP_STORE_ONLY_BARRIER=1` | 对照：intranode/HT 卡在 `notify_dispatch` 时，store-only barrier 是否解决 |
| F5 | F3 + `ROCSHMEM_GDA_RAIL_ONLY=1` | 已知该设置本身不能解 F3 的卡死，仅作排除项 |

---

## 10. 负向 / 边界用例

每条都应**快速、明确地失败**（几秒内给出可读报错），而不是挂死。

| ID | 操作 | 预期报错 |
|---|---|---|
| N1 | `MNVL_NPES=8 bash run_super_node.sh 2 <r> lowl_multi` | `ROCSHMEM_IPC_MNVL_NPES must be one of 4, 16, 32, or 40`（C++ 侧 `get_layered_nvl_peers` 同样断言） |
| N2 | `MNVL_NPES=16`，总卡数 20 | 脚本报 `ranks (20) must be <= or a multiple of MNVL_NPES (16)`；绕过脚本直接跑则 `EP size 20 must be a multiple of ROCSHMEM_IPC_MNVL_NPES (16)` |
| N3 | `NUM_EXPERTS=250` | 脚本报 `NUM_EXPERTS must be a multiple of ranks` |
| N3b | EP40 或 EP80 不设 `NUM_EXPERTS`（默认 256） | 同 N3；EP40/EP80 要用 320 |
| N4 | `DEEPEP_ENABLE_LL_LAYERED_OPT=maybe` | `ValueError: Invalid boolean value for DEEPEP_ENABLE_LL_LAYERED_OPT` |
| N5 | `DEEPEP_TEST_FORCE_ROUTE_MODE=DEVELOP_ADAPTIVE`，不设 `ALLOW` | `DEEPEP_TEST_FORCE_ROUTE_MODE requires DEEPEP_TEST_ALLOW_FORCE_ROUTE_MODE=1` |
| N6 | `DEEPEP_TEST_FORCE_ROUTE_MODE=LAYERED_OPT`（ALLOW=1） | `test-only forced route LAYERED_OPT is not allowed` |
| N7 | `BUILD_BNXT=ON` 但不加 `ROCM_DISABLE_MULTIQP=ON`，跑 LL | device 端 `assert(false)` core dump（预期失败，证明必须关多 QP） |
| N8 | `DEEP_EP_NORMAL_MNVL=1` 且 `num_ranks=12` | `EP_HOST_ASSERT`：num_ranks 必须 ∈ {2,4,8,16,32,40} |
| N9 | `DEEP_EP_DEVICE_TO_HCA_MAPPING` 缺当前设备（duSHMEM） | `Current HIP device X not found in DEEP_EP_DEVICE_TO_HCA_MAPPING` |
| N10 | `BUILD_ALL_NIC=ON BUILD_XSC=ON ./build.sh rocshmem` | build.sh 直接报错退出 |
| N11 | `Buffer.set_num_sms(25)` | 断言 `new_num_sms % 2 == 0`；`26` 则 `% 3 == 0` 断言（需 6 的倍数） |
| N12 | 关闭 ACS UpstreamFwd 后跑 LL（仅在隔离环境） | LL 输出乱码 / 精度错 → 说明是环境问题而非 DeepEP |

---

## 11. 故障排查速查

| 现象 | 先查 | 常见根因 |
|---|---|---|
| `modify_qp RTR EINVAL` | `ROCSHMEM_IB_GID_INDEX` | xsc 要 5；GID 表读取失败时的回退 |
| `modify_qp RTR ETIMEDOUT(110)` | GID / 轨道 | RoCE GID 选错；多轨隔离组网跨轨 RTR 需 `ROCSHMEM_GDA_RAIL_ONLY=1`（xsc） |
| LL 卡在 `clean_low_latency_buffer`，无报错 | 组网是否多轨 | shca 双轨未设 `RAIL_ONLY` |
| `xscdv_devx_create_qp: Input/output error` | `num_sms` / QP 数 | xsc 的 `num_sms` 须 ≤24 |
| `WQ_CATAS_ERROR`（health monitor 0x880200d） | GPU 与网卡是否同 root complex | shca 跨根 GDA；先查拓扑再查代码 |
| LL 输出乱码 / P2P 读到旧数据 | ACS UpstreamFwd | 关闭会导致 GPU P2P 读错；容器内 `setpci` 打开 |
| intranode / HT 卡 `notify_dispatch` | 是否跨 HSL 组 | 组间 P2P atomic 不通（GCEA 0x2330）；试 `DEEPEP_STORE_ONLY_BARRIER=1` |
| `failed to import internode buffer`（NCCL） | 残留 `spawn_main` | 上次 timeout 没清子进程，GPU 仍 100%；`pkill -f test_low_latency.py` 匹配不到它们，要按 `spawn_main` 查 |
| 某台机器起不来、其余机器卡住 | 所有机器残留进程 | 清残留并换 `MASTER_PORT` |
| LL 分层精度错（多 EP） | header 重叠 store | 先整拷再局部 patch 同一地址 |
| combine 偶发卡死（XDP + MNVL） | 存储/残留进程/XDP | 用 `py-spy dump --pid <spawn_main pid>` 看：停在 combine 后的 `calc_diff` 即 combine kernel 没结束；优先怀疑 XDP+MNVL，对照 `GDR_DISABLE_XDP=1` |
| MNVL 下 `GDR_DISABLE_XDP` 设不设性能都一样 | rocSHMEM 版本 | 旧版在 `ipc_mnvl==1` 时强制 Finegrained，XDP 没用上 |
| ssh 到节点报 `Permission denied (publickey)`、ssh 卡住、编译日志为空 | 共享存储（/public） | 共享盘卡顿，`authorized_keys`/代码目录读不出来；等恢复再测，不是代码或配置问题 |
| `git apply --3way` 报 `insufficient permission for adding an object` | `.git/objects` 属主 | 共享盘仓库在容器里被 root 用过，留下 root 属主目录；改名后用自己的身份复制回来，`git fsck --connectivity-only` 确认 |
| norm EP32 `recv_topk_idx.eq(i).sum()==count` 断言 | 是否含 2026-10-27 修复 | `Buffer::total_bytes` 32 位溢出，应已修；再现即回归 |
| 训练框架里 DeepEP 比单测慢很多 | `get_buffer` 是否每次重建 `Buffer.__init__` | MNVL 下 `num_rdma_bytes` 需保持请求值，否则按大小复用失败（见 `deepep-train-skills`） |

要定位具体 hang 在哪个 kernel / rocSHMEM 调用，可参考 `deepep-rocshmem-debug` skill；`DEEPEP_DEVICE_DEBUG` 是 `internode_ll.cu` 顶部的**编译期**宏（默认被注释），打开需重新编译。

---

## 12. 推荐回归顺序

按「便宜、前置少」到「贵、前置多」：

1. **Tier 0（5 分钟，单机）**：§3 自检 → A1 → A2 → N4/N5/N6/N11（纯 Python 的负向用例）
2. **Tier 1（两机普通节点）**：A3 → A4（分层 OPT 开/关各一次）→ E1 矩阵 + 路由遥测
3. **Tier 2（网卡矩阵，按实际硬件选）**：B1 / B2 / B3 / B5
4. **Tier 3（超节点）**：C5 → C1 → C2 → C3（MNVL_NPES=4 → 16 → 32 逐级放大）→ C4 对照 → C3b（EP40 → EP80，需要两个超节点）
5. **Tier 4（XDP 与稳定性）**：D1–D4、D7（每项 ≥3 次，D4 ≥7 次）→ E3 校准
6. **Tier 5（特殊机型）**：F1–F5 仅在「前4/后4」机型上跑

每升一级前，上一级必须全过。

---

## 13. 结果记录模板

```
场景: <ID，如 C3-MNVL_NPES=16>
日期/集群/节点: <...>          代码版本: <commit 或 whl 名>
编译选项: <BUILD_* / ROCM_DISABLE_*>
环境变量（相对默认值的差异）: <...>
命令: <完整命令行>
xdp_size: <值>     ACS UpstreamFwd: <开/关>
结果: PASS / FAIL / HANG        次数: <通过 n / 共 m>
性能: dispatch <GB/s, us>  combine <GB/s, us>
失败现象与日志要点: <关键报错原文>
已排除: <...>        未验证/不确定: <...>
```

> 如实记录：失败就写失败和原始输出，跳过的步骤写「未执行」，不要把「待验证」写成「已验证」。
