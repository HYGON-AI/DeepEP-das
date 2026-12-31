# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

import os
from typing import Callable, List, Optional, Tuple, Union

import torch
import torch.distributed as dist

from . import deep_ep_cpp
from .deep_ep_cpp import Config, EventHandle

from .low_latency_policy import LowLatencyRouteMode, RouteHint
from .low_latency_calibration import (
    LowLatencyCalibration,
    initialize_low_latency_calibration,
)

from .utils import EventOverlap, check_nvlink_connections, _get_rocshmem_heap_size, _get_env_bool, _get_env_int

class Buffer:
    """
    The core expert-parallel (EP) communication buffers for Mixture of Experts (MoE) model, which supports:
        - high-throughput intranode all-to-all (dispatch and combine, using NVLink)
        - high-throughput internode all-to-all (dispatch and combine, using RDMA and NVLink)
        - low-latency all-to-all (dispatch and combine, using RDMA)

    Attributes:
        num_sms: the SMs used in high-throughput kernels.
        rank: the local rank number.
        group_size: the number of ranks in the group.
        group: the communication group.
        num_nvl_bytes: the buffer size for intranode NVLink communication.
        num_rdma_bytes: the buffer size for internode (also for intranode with low-latency mode) RDMA communication.
        runtime: the C++ runtime.
    """

    num_sms: int = 24

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_nvl_bytes: int = 0,
        num_rdma_bytes: int = 0,
        low_latency_mode: bool = False,
        num_qps_per_rank: int = 24,
        allow_nvlink_for_low_latency_mode: bool = True,
        allow_mnnvl: bool = False,
        explicitly_destroy: bool = False,
        enable_shrink: bool = False,
        enable_combine_overlap: bool = False,
    ) -> None:
        """
        Initialize the communication buffer.

        Arguments:
            group: the communication group.
            num_nvl_bytes: the buffer size for intranode NVLink communication.
            num_rdma_bytes: the buffer size for internode (also for intranode with low-latency mode) RDMA communication.
            low_latency_mode: whether to enable low-latency mode.
            num_qps_per_rank: the number of QPs for RDMA, the low-latency mode requires that this number equals
                to the number of local experts.
            allow_nvlink_for_low_latency_mode: whether allow NVLink traffic for low-latency mode, you should notice
                this is somehow incompatible with the hook-based overlapping.
                Warning: PCIe connections may lead to errors due to memory ordering issues,
                please make sure all connections are via NVLink.
            allow_mnnvl: whether to allow MNNVL, not used.
            explicitly_destroy: If this flag is set to True, you need to explicitly call `destroy()` to release resources;
                otherwise, the resources will be released by the destructor.
                Note: Releasing resources in the destructor may cause Python's exception handling process to hang.
            enable_shrink: whether to enable shrink mode. The enable mode allocates a mask buffer to support masking ranks dynamically.
            enable_combine_overlap: deepgemm DOWN gemm overlop combine send
        """
        check_nvlink_connections(group)

        # Initialize the CPP runtime
        self.rank = group.rank()
        self.group_size = group.size()
        self.group = group
        self.num_nvl_bytes = num_nvl_bytes
        self.num_rdma_bytes = num_rdma_bytes
        self.low_latency_mode = low_latency_mode
        self.explicitly_destroy = explicitly_destroy
        self.enable_shrink = enable_shrink
        self._low_latency_calibration = LowLatencyCalibration()
        # Fused scatter arguments, set for the duration of one dispatch_scatter call so that
        # dispatch keeps its upstream signature.
        self._fused_scatter = None
        # Fused gather arguments, likewise for combine_gather and combine.
        self._fused_gather = None
        # Public backend switches are process-startup contracts. Snapshot them
        # once so the hot selector does not repeatedly parse the environment.
        self.use_layout_opt = not _get_env_bool("DEEP_EP_DISABLE_LAYOUT_OPT", False)
        self._low_latency_opt_requested = _get_env_bool(
            "DEEPEP_ENABLE_LL_LAYERED_OPT", False)
        self._low_latency_develop_requested = _get_env_bool(
            "DEEPEP_ENABLE_LL_LAYERED_DEVELOP", False)
        self._low_latency_test_forced_route = os.getenv(
            "DEEPEP_TEST_FORCE_ROUTE_MODE", "").strip()
        self._low_latency_test_force_combine_opt = _get_env_bool(
            "DEEPEP_TEST_FORCE_COMBINE_LAYERED_OPT", False)
        enable_ll_layered_opt = (
            self.is_ll_layered_opt_enabled(self.group_size) or
            self.is_ll_layered_develop_enabled(self.group_size)
        )
        ll_layered_opt_token_nums_threshold = self.ll_layered_opt_token_nums_threshold()

        if enable_ll_layered_opt and enable_shrink:
            print("DeepEP [ERROR] not support shrink, disable it", flush=True)
            enable_shrink = False
        # NOTES: keep the parsing consistent with C++ (`Config::get_nvl_buffer_size_hint`) and rocSHMEM
        # (`ROCSHMEM_IPC_MNVL` is parsed as an integer there)
        normal_mnnvl = _get_env_bool("DEEP_EP_NORMAL_MNVL", False)
        if normal_mnnvl and low_latency_mode and os.getenv("ROCSHMEM_IPC_MNVL") is None:
            os.environ["ROCSHMEM_IPC_MNVL"] = "1"
        lowl_mnnvl = _get_env_int("ROCSHMEM_IPC_MNVL", 0) == 1
        if normal_mnnvl and not low_latency_mode:
            # NOTES: only the runtime skips the RDMA buffer; `self.num_rdma_bytes` keeps the requested size,
            # otherwise callers that reuse buffers by size (e.g. Megatron `get_buffer`) recreate it on every call
            num_rdma_bytes = 0
        if lowl_mnnvl:
            mnvl_npes = _get_env_int("ROCSHMEM_IPC_MNVL_NPES", 32)
            if self.group_size <= mnvl_npes:
                os.environ["ROCSHMEM_BACKEND"] = "ipc"
            else:
                assert self.group_size % mnvl_npes == 0, \
                    f"EP size {self.group_size} must be a multiple of ROCSHMEM_IPC_MNVL_NPES ({mnvl_npes})"
                # The canonical layered kernel uses the MNVL super-node width
                # for its IPC peer group and RDMA same-card mapping.
                os.environ.setdefault("ROCSHMEM_BACKEND", "gda")

        self.runtime = deep_ep_cpp.Buffer(
            self.rank,
            self.group_size,
            num_nvl_bytes,
            num_rdma_bytes,
            low_latency_mode,
            explicitly_destroy,
            enable_shrink,
            enable_combine_overlap,
            enable_ll_layered_opt,
            False,
            ll_layered_opt_token_nums_threshold,
            normal_mnnvl,
        )

        # Synchronize device IDs
        device_ids = [
            None,
        ] * self.group_size
        local_device_id = self.runtime.get_local_device_id()
        dist.all_gather_object(device_ids, local_device_id, group)

        # Synchronize IPC handles
        ipc_handles = [
            None,
        ] * self.group_size
        local_ipc_handle = self.runtime.get_local_ipc_handle()
        dist.all_gather_object(ipc_handles, local_ipc_handle, group)

        # Synchronize DUSHMEM unique IDs
        root_unique_id = None
        if num_rdma_bytes > 0 and (self.runtime.get_num_rdma_ranks() > 1 or low_latency_mode):
            # Enable IBGDA
            assert Buffer.num_sms % 3 == 0, "Internode ht requires num_sms % 3 == 0"
            self._setup_device_hca_mapping()
            assert num_qps_per_rank > 0
            os.environ["DUSHMEM_DISABLE_P2P"] = "0" if allow_nvlink_for_low_latency_mode else "1"
            os.environ["DUSHMEM_IB_ENABLE_IBGDA"] = "0"  # force_use_ibrc
            os.environ["DUSHMEM_IBGDA_NIC_HANDLER"] = "gpu"
            os.environ["DUSHMEM_ENABLE_NIC_PE_MAPPING"] = "1"
            os.environ["DUSHMEM_IBGDA_NUM_RC_PER_PE"] = f"{num_qps_per_rank}"
            os.environ["DUSHMEM_MAX_TEAMS"] = "7"
            os.environ["DUSHMEM_DISABLE_NVLS"] = "1"

            ll_need_default = (num_qps_per_rank + 1) * self.group_size
            ht_need_user_ctx = max(32, Buffer.num_sms)
            is_pure_ll = (self.num_nvl_bytes == 0 and low_latency_mode)
            is_pure_ht = (self.num_nvl_bytes > 0 and not low_latency_mode)
            if is_pure_ll:
                need_default = ll_need_default
                need_user_ctx = 1
            elif is_pure_ht:
                need_default = self.group_size
                need_user_ctx = ht_need_user_ctx
            else:  # auto
                need_default = ll_need_default
                need_user_ctx = ht_need_user_ctx

            self.gda_num_qps_per_pe = max(int(os.environ.get('ROCSHMEM_GDA_NUM_QPS_PER_PE_DEFAULT_CTX', '0')), need_default)
            os.environ["ROCSHMEM_GDA_NUM_QPS_DEFAULT_CTX"] = str(self.gda_num_qps_per_pe)
            os.environ["ROCSHMEM_MAX_NUM_CONTEXTS"] = str(need_user_ctx)
            if self.num_rdma_bytes > 0:
                os.environ["ROCSHMEM_HEAP_SIZE"] = str(_get_rocshmem_heap_size(self.num_rdma_bytes))
            if self.group_size <= 8 and os.environ.get("ROCSHMEM_BACKEND") is None:
                os.environ["ROCSHMEM_BACKEND"] = "ipc"
                assert not enable_ll_layered_opt, "layered low-latency kernels unsupported with intranode"

            # Synchronize using the root ID
            dushmem_unique_ids = [
                None,
            ] * self.group_size
            if (low_latency_mode and self.rank == 0) or (
                not low_latency_mode and self.runtime.get_rdma_rank() == 0
            ):
                root_unique_id = self.runtime.get_local_dushmem_unique_id()
            dist.all_gather_object(dushmem_unique_ids, root_unique_id, group)
            root_unique_id = dushmem_unique_ids[
                0 if low_latency_mode else self.runtime.get_root_rdma_rank(True)
            ]

        # Make CPP runtime available
        self.runtime.sync(device_ids, ipc_handles, root_unique_id)
        assert self.runtime.is_available()
        if (low_latency_mode and self._low_latency_develop_requested and
                not self._low_latency_opt_requested):
            self._low_latency_calibration = \
                initialize_low_latency_calibration(group, self.runtime)

    def _setup_device_hca_mapping(self):
        """
        Set up device to NIC mapping using DEEP_EP_DEVICE_TO_HCA_MAPPING environment variable.
        The mapping format is: "0:mlx5_0:1,1:mlx5_1:1,..." where each entry maps a CUDA device ID
        to an HCA name separated by colon. HCA name can include additional suffixes like ":1".
        """
        if 'DEEP_EP_DEVICE_TO_HCA_MAPPING' in os.environ:
            device_mapping = {}
            mapping_str = os.environ['DEEP_EP_DEVICE_TO_HCA_MAPPING']
            # Parse mapping string like "0:mlx5_0:1,1:mlx5_1:1,..."
            for mapping in mapping_str.split(','):
                assert ':' in mapping, f"Invalid mapping format '{mapping}' in DEEP_EP_DEVICE_TO_HCA_MAPPING. Expected format: '<device_id>:<hca_name>'"
                parts = mapping.split(':', 1)  # Split only on first colon
                device_id = int(parts[0])
                hca_name = parts[1]  # Keep the rest as HCA name (including :1)
                device_mapping[device_id] = hca_name

            # Get current device and set appropriate HCA
            current_device = torch.cuda.current_device()
            assert current_device in device_mapping, f"Current HIP device {current_device} not found in DEEP_EP_DEVICE_TO_HCA_MAPPING"
            os.environ['DUSHMEM_ENABLE_PE_MAPPING'] = '1'
            os.environ['DUSHMEM_HCA_LIST'] = device_mapping[current_device]

    def destroy(self):
        """
        Destroy the cpp runtime and release resources.

        """

        assert self.explicitly_destroy, "`explicitly_destroy` flag must be set"

        self.runtime.destroy()
        self.runtime = None

    @staticmethod
    def is_ll_layered_opt_enabled(group_size: int = 8) -> bool:
        """
        Resolve low-latency layered mode from the environment.

        DEEPEP_ENABLE_LL_LAYERED_OPT accepts 1/0, true/false, yes/no, and on/off.
        """
        if group_size <= 8:
            return False
        return _get_env_bool("DEEPEP_ENABLE_LL_LAYERED_OPT", False)

    @staticmethod
    def is_ll_layered_develop_enabled(group_size: int = 8) -> bool:
        """Resolve the unified layered_develop backend from the environment."""
        if group_size <= 8:
            return False
        return _get_env_bool("DEEPEP_ENABLE_LL_LAYERED_DEVELOP", False)

    @staticmethod
    def ll_layered_opt_token_nums_threshold() -> bool:
        """
        When DEEPEP_ENABLE_LL_LAYERED_OPT is set, optimization will only be enabled if this environment variable
        is set to be greater than or equal to that value.
        A value of 0 means all are enabled by default.
        """
        return _get_env_int("DEEPEP_LL_LAYERED_OPT_TOKEN_NUMS_THRESHOLD", 0)

    @staticmethod
    def set_num_sms(new_num_sms: int) -> None:
        """
        Set the number of SMs to use in high-throughput kernels.

        Arguments:
            new_num_sms: the new number to be set.
        """

        assert new_num_sms % 2 == 0, "The SM count must be new_num_sms % 2 == 0"
        Buffer.num_sms = new_num_sms

    @staticmethod
    def capture() -> EventOverlap:
        """
        Capture a CUDA event on the current stream, i.e. `torch.cuda.current_stream()`.

        Returns:
            event: the captured event.
        """
        return EventOverlap(EventHandle())

    @staticmethod
    def get_low_latency_rdma_size_hint(
        num_max_dispatch_tokens_per_rank: int, hidden: int, num_ranks: int, num_experts: int, 
        quant_group_size: int = 0, num_topk: int = 8
    ) -> int:
        """
        Get a minimum size requirement for the RDMA buffer. The size calculation will be done with BF16.

        Arguments:
            num_max_dispatch_tokens_per_rank: the maximum number of tokens to dispatch, all the ranks must hold the same value.
            hidden: the hidden dimension of each token.
            num_ranks: the number of EP group ranks.
            num_experts: the number of all experts.
            quant_group_size: the group size if use quant.

        Returns:
            size: the RDMA buffer size recommended.
        """
        enable_ll_layered_opt = (
            Buffer.is_ll_layered_opt_enabled(num_ranks) or
            Buffer.is_ll_layered_develop_enabled(num_ranks)
        )
        ll_layered_opt_token_nums_threshold = Buffer.ll_layered_opt_token_nums_threshold()
        layered_nvl_peers = (
            min(_get_env_int("ROCSHMEM_IPC_MNVL_NPES", 32), num_ranks)
            if _get_env_int("ROCSHMEM_IPC_MNVL", 0) == 1
            else min(8, num_ranks)
        )
        return deep_ep_cpp.get_low_latency_rdma_size_hint(
            num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts, 
            quant_group_size, enable_ll_layered_opt, False,
            ll_layered_opt_token_nums_threshold, num_topk, layered_nvl_peers
        )

    def get_comm_stream(self) -> torch.Stream:
        """
        Get the communication stream.

        Returns:
            stream: the communication stream.
        """
        ts: torch.Stream = self.runtime.get_comm_stream()
        return torch.cuda.Stream(
            stream_id=ts.stream_id, device_index=ts.device_index, device_type=ts.device_type
        )

    def get_local_buffer_tensor(
        self,
        dtype: torch.dtype,
        size: Optional[torch.Size] = None,
        offset: int = 0,
        use_rdma_buffer: bool = False,
    ) -> torch.Tensor:
        """
        Get the raw buffer (slice supported) as a PyTorch tensor.

        Argument:
            dtype: the data type (PyTorch `dtype`) for the tensor.
            size: the slice size (by elements) to get from the buffer.
            offset: the offset of the beginning element.
            use_rdma_buffer: whether to return the RDMA buffer.
        """
        tensor = self.runtime.get_local_buffer_tensor(dtype, offset, use_rdma_buffer)
        if size is None:
            return tensor

        assert tensor.numel() >= size.numel()
        return tensor[: size.numel()].view(size)

    @staticmethod
    def _unpack_bias(bias: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]):
        bias_0, bias_1 = None, None
        if isinstance(bias, torch.Tensor):
            bias_0 = bias
        elif isinstance(bias, tuple):
            assert len(bias) == 2
            bias_0, bias_1 = bias
        return bias_0, bias_1

    @staticmethod
    def get_dispatch_config(num_ranks: int) -> Config:
        """
        Get a recommended dispatch config.

        Argument:
            num_ranks: the number of ranks.

        Returns:
            config: the recommended config.
        """

        # TODO: automatically tune
        config_map = {
            2: Config(Buffer.num_sms, 24, 256, 6, 128),
            4: Config(Buffer.num_sms, 6, 256, 6, 128),
            8: Config(Buffer.num_sms, 6, 256, 6, 128),
            # 16: Config(Buffer.num_sms, 36, 288, 20, 128),
            16: Config(Buffer.num_sms, 8, 512, 16, 128),
            24: Config(Buffer.num_sms, 8, 512, 32, 128),
            32: Config(Buffer.num_sms, 32, 512, 32, 128),
            40: Config(Buffer.num_sms, 32, 512, 32, 128),
            64: Config(Buffer.num_sms, 20, 512, 28, 128),
            128: Config(Buffer.num_sms, 20, 560, 32, 128),
            144: Config(Buffer.num_sms, 32, 720, 12, 128),
            160: Config(Buffer.num_sms, 28, 720, 12, 128),
        }
        assert num_ranks in config_map, f"Unsupported number of EP ranks: {num_ranks}"
        return config_map[num_ranks]

    @staticmethod
    def get_combine_config(num_ranks: int) -> Config:
        """
        Get a recommended combine config.

        Argument:
            num_ranks: the number of ranks.

        Returns:
            config: the recommended config.
        """

        # TODO: automatically tune
        config_map = {
            2: Config(Buffer.num_sms, 10, 256, 6, 128),
            4: Config(Buffer.num_sms, 9, 256, 6, 128),
            8: Config(Buffer.num_sms, 4, 256, 6, 128),
            # 16: Config(Buffer.num_sms, 4, 288, 12, 128),
            16: Config(Buffer.num_sms, 8, 512, 16, 128),
            24: Config(Buffer.num_sms, 1, 288, 8, 128),
            32: Config(Buffer.num_sms, 1, 288, 8, 128),
            40: Config(Buffer.num_sms, 1, 288, 8, 128),
            64: Config(Buffer.num_sms, 1, 288, 20, 128),
            128: Config(Buffer.num_sms, 1, 560, 12, 128),
            144: Config(Buffer.num_sms, 2, 720, 8, 128),
            160: Config(Buffer.num_sms, 2, 720, 8, 128),
        }
        assert num_ranks in config_map, f"Unsupported number of EP ranks: {num_ranks}"
        return config_map[num_ranks]

    # noinspection PyTypeChecker
    def get_dispatch_layout(
        self,
        topk_idx: torch.Tensor,
        num_experts: int,
        previous_event: Optional[EventOverlap] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, EventOverlap]:
        """
        Calculate the layout required for later communication. Standard internode and normal MNVL
        layouts use the legacy kernel. Incompatible low-latency IPC group widths are rejected.
        Set DEEP_EP_DISABLE_LAYOUT_OPT=1 before constructing the Buffer to force the legacy
        kernel for both layout APIs.

        Arguments:
            topk_idx: `[num_tokens, num_topk]`, dtype must be `torch.int64`, the expert indices selected by each token,
                `-1` means no selections.
            num_experts: the number of experts, divisible by the group size.
            previous_event: the event to wait before actually executing the kernel.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            allocate_on_comm_stream: control whether all the allocated tensors' ownership to be on the communication stream.

        Returns:
            num_tokens_per_rank: `[num_ranks]` with `torch.int`, the number of tokens to be sent to each rank.
            num_tokens_per_rdma_rank: `[num_rdma_ranks]` with `torch.int`, the number of tokens to be sent to each RDMA
                rank (with the same GPU index), return `None` for intranode settings.
            num_tokens_per_expert: `[num_experts]` with `torch.int`, the number of tokens to be sent to each expert.
            is_token_in_rank: `[num_tokens, num_ranks]` with `torch.bool`, whether a token be sent to a rank.
            event: the event after executing the kernel (valid only if `async_finish` is set).
        """
        num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, event = (
            self.runtime.get_dispatch_layout(
                topk_idx,
                num_experts,
                getattr(previous_event, "event", None),
                async_finish,
                allocate_on_comm_stream,
                self.use_layout_opt,
            )
        )
        return (
            num_tokens_per_rank,
            num_tokens_per_rdma_rank,
            num_tokens_per_expert,
            is_token_in_rank,
            EventOverlap(event),
        )

    def get_dispatch_layout_out(
        self,
        topk_idx: torch.Tensor,
        num_experts: int,
        num_tokens_per_rank: torch.Tensor,
        num_tokens_per_rdma_rank: Optional[torch.Tensor],
        num_tokens_per_expert: torch.Tensor,
        is_token_in_rank: torch.Tensor,
    ) -> None:
        """Write intranode layout outputs on the current stream.

        Requires one ordinary IPC group of at most eight ranks, without normal MNVL.
        Pass None for num_tokens_per_rdma_rank and contiguous, non-overlapping
        tensors with the same shapes, dtypes and device as the normal API.
        Contents are overwritten, not accumulated. The caller owns the outputs
        and must finish consuming them before reuse. Use get_dispatch_layout
        for asynchronous communication-stream execution and event handling.
        """
        self.runtime.get_dispatch_layout_out(
            topk_idx, num_experts, num_tokens_per_rank, num_tokens_per_rdma_rank,
            num_tokens_per_expert, is_token_in_rank, self.use_layout_opt,
        )

    # noinspection PyTypeChecker
    def dispatch(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        handle: Optional[Tuple] = None,
        num_tokens_per_rank: Optional[torch.Tensor] = None,
        num_tokens_per_rdma_rank: Optional[torch.Tensor] = None,
        is_token_in_rank: Optional[torch.Tensor] = None,
        num_tokens_per_expert: Optional[torch.Tensor] = None,
        topk_idx: Optional[torch.Tensor] = None,
        topk_weights: Optional[torch.Tensor] = None,
        expert_alignment: int = 1,
        num_worst_tokens: int = 0,
        config: Optional[Config] = None,
        previous_event: Optional[EventOverlap] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
        num_recv_tokens_per_expert_as_cuda: bool = False,
    ) -> Tuple[
        Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        List[int],
        torch.Tensor,
        Tuple,
        EventOverlap,
    ]:
        """
        Dispatch tokens to different ranks, both intranode and internode settings are supported.
        Intranode kernels require all the ranks should be visible via NVLink.
        Internode kernels require the ranks in a node should be visible via NVLink, while the ranks with the same GPU
            index should be visible via RDMA.

        Arguments:
            x: `torch.Tensor` or tuple of `torch.Tensor`, for the first type, the shape must be `[num_tokens, hidden]`,
                and type must be `torch.bfloat16`; for the second type, the first element of the tuple must be shaped as
                `[num_tokens, hidden]` with type `torch.float8_e4m3fn`, the second must be `[num_tokens, hidden // 128]`
                 (requiring divisible) with type `torch.float`.
            handle: an optional communication handle, if set, the CPU will reuse the layout information to save some time.
            num_tokens_per_rank: `[num_ranks]` with `torch.int`, the number of tokens to be sent to each rank.
            num_tokens_per_rdma_rank: `[num_rdma_ranks]` with `torch.int`, the number of tokens to be sent to each RDMA
                rank (with the same GPU index), return `None` for intranode settings.
            is_token_in_rank: `[num_tokens, num_ranks]` with `torch.bool`, whether a token be sent to a rank.
            num_tokens_per_expert: `[num_experts]` with `torch.int`, the number of tokens to be sent to each expert.
            topk_idx: `[num_tokens, num_topk]` with `torch.int64`, the expert indices selected by each token,
                `-1` means no selections.
            topk_weights: `[num_tokens, num_topk]` with `torch.float`, the expert weights of each token to dispatch.
            expert_alignment: align the number of tokens received by each local expert to this variable.
            num_worst_tokens: the worst number of tokens to receive, if specified, there will be no CPU sync, and it
                will be CUDA-graph compatible for both intranode and internode normal kernels. Internode forward
                dispatch requires top-k IDs and weights in this mode. The bound must cover both the tokens
                received by this rank and the RDMA tokens it forwards to all local ranks.
            config: the performance tuning config.
            previous_event: the event to wait before actually executing the kernel.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            allocate_on_comm_stream: control whether all the allocated tensors' ownership to be on the communication stream.
            num_recv_tokens_per_expert_as_cuda: control return num_recv_tokens_per_expert as cuda tensor or python list.
        Returns:
            recv_x: received tokens, the same type and tuple as the input `x`, but the number of tokens equals to the
                received token count.
            recv_topk_idx: received expert indices.
            recv_topk_weights: received expert weights.
            num_recv_tokens_per_expert: Python list or cuda tensor shaped `[num_local_experts]`, the received token count by
                each local expert, aligned to the input `expert_alignment`. If `num_worst_tokens` is specified, the list
                will be empty.
            handle: the returned communication handle.
            event: the event after executing the kernel (valid only if `async_finish` is set).
        """
        # Default config
        config = self.get_dispatch_config(self.group_size) if config is None else config

        # Set for one call by dispatch_scatter, so dispatch keeps the upstream signature and a
        # caller can feature-detect the fusion with hasattr(buffer, "dispatch_scatter").
        scatter_x, scatter_x_scales, scatter_output_index, scatter_m_indices, drop_on_overflow, scatter_stats, scatter_topk_weights = (
            self._fused_scatter if self._fused_scatter is not None
            else (None, None, None, None, False, None, None)
        )

        # Internode
        if self.runtime.get_num_rdma_ranks() > 1:
            if self._fused_scatter is not None:
                if (isinstance(x, tuple) or x.dtype != torch.bfloat16
                        or scatter_x_scales is not None
                        or num_recv_tokens_per_expert_as_cuda):
                    raise NotImplementedError(
                        "internode dispatch_scatter requires BF16 without scales or CUDA counts"
                    )
                if scatter_x is None or scatter_output_index is None:
                    raise ValueError("internode dispatch_scatter requires scatter buffers")
                if handle is None:
                    if topk_idx is None or topk_weights is None:
                        raise ValueError("uncached internode dispatch_scatter requires top-k IDs and weights")
                else:
                    if topk_idx is not None or topk_weights is not None:
                        raise ValueError("cached internode dispatch_scatter does not take top-k IDs or weights")
                    if scatter_m_indices is not None or scatter_topk_weights is not None:
                        raise ValueError(
                            "cached internode dispatch_scatter reuses forward m_indices and per-row weights; "
                            "do not pass them again"
                        )
            return self.internode_dispatch(
                x,
                handle,
                num_tokens_per_rank,
                num_tokens_per_rdma_rank,
                is_token_in_rank,
                num_tokens_per_expert,
                topk_idx,
                topk_weights,
                expert_alignment,
                config,
                previous_event,
                async_finish,
                allocate_on_comm_stream,
                num_worst_tokens=num_worst_tokens,
            )

        # Launch the kernel with cached or non-cached mode
        x, x_scales = x if isinstance(x, tuple) else (x, None)
        if handle is not None:
            # Cached scatter replay: reuse the forward-generated layout.
            if scatter_m_indices is not None:
                raise ValueError(
                    "scatter_m_indices cannot be passed in cached mode; "
                    "it is fixed by the forward dispatch"
                )
            if scatter_topk_weights is not None:
                raise ValueError(
                    "scatter_topk_weights cannot be passed in cached mode; "
                    "the forward dispatch already placed them"
                )
            assert topk_idx is None and topk_weights is None
            (
                rank_prefix_matrix,
                channel_prefix_matrix,
                recv_channel_prefix_matrix,
                recv_src_idx,
                is_token_in_rank,
                send_head,
            ) = handle
            num_recv_tokens = recv_src_idx.size(0)
            recv_x, recv_x_scales, _, _, _, _, _, _, _, _, _, event = self.runtime.intranode_dispatch(
                x,
                x_scales,
                None,
                None,
                None,
                is_token_in_rank,
                None,
                num_recv_tokens,
                rank_prefix_matrix,
                channel_prefix_matrix,
                expert_alignment,
                num_worst_tokens,
                config,
                getattr(previous_event, "event", None),
                async_finish,
                allocate_on_comm_stream,
                scatter_x,
                scatter_x_scales,
                scatter_output_index,
                # Replay never rewrites m_indices: the forward dispatch already fixed it.
                None,
                None,
                # In cached mode the drop flag is a no-op: the replayed index already marks
                # dropped routes with -1 and they are skipped.
                drop_on_overflow,
                scatter_stats,
            )
            return (
                (recv_x, recv_x_scales) if x_scales is not None else recv_x,
                None,
                None,
                None,
                None,
                EventOverlap(event),
            )
        else:
            assert (
                num_tokens_per_rank is not None
                and is_token_in_rank is not None
                and num_tokens_per_expert is not None
            )
            (
                recv_x,
                recv_x_scales,
                recv_topk_idx,
                recv_topk_weights,
                num_recv_tokens_per_expert_list,
                num_recv_tokens_per_expert_cuda,
                rank_prefix_matrix,
                channel_prefix_matrix,
                recv_channel_prefix_matrix,
                recv_src_idx,
                send_head,
                event,
            ) = self.runtime.intranode_dispatch(
                x,
                x_scales,
                topk_idx,
                topk_weights,
                num_tokens_per_rank,
                is_token_in_rank,
                num_tokens_per_expert,
                0,
                None,
                None,
                expert_alignment,
                num_worst_tokens,
                config,
                getattr(previous_event, "event", None),
                async_finish,
                allocate_on_comm_stream,
                scatter_x,
                scatter_x_scales,
                scatter_output_index,
                scatter_m_indices,
                scatter_topk_weights,
                drop_on_overflow,
                scatter_stats,
            )
            handle = (
                rank_prefix_matrix,
                channel_prefix_matrix,
                recv_channel_prefix_matrix,
                recv_src_idx,
                is_token_in_rank,
                send_head,
            )
            return (
                (recv_x, recv_x_scales) if x_scales is not None else recv_x,
                recv_topk_idx,
                recv_topk_weights,
                (
                    num_recv_tokens_per_expert_cuda
                    if num_recv_tokens_per_expert_as_cuda
                    else num_recv_tokens_per_expert_list
                ),
                handle,
                EventOverlap(event),
            )

    # noinspection PyTypeChecker
    def combine(
        self,
        x: torch.Tensor,
        handle: Tuple,
        topk_weights: Optional[torch.Tensor] = None,
        bias: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]] = None,
        config: Optional[Config] = None,
        previous_event: Optional[EventOverlap] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], EventOverlap]:
        """
        Combine (reduce) tokens (addition **without** weights) from different ranks, both intranode and internode
            settings are supported.
        Intranode kernels require all the ranks should be visible via NVLink.
        Internode kernels require the ranks in a node should be visible via NVLink, while the ranks with the same GPU
            index should be visible via RDMA.

        Arguments:
            x: `[num_tokens, hidden]` with `torch.bfloat16`, the tokens to send for reducing to its original ranks.
            handle: a must-set communication handle, you can obtain this from the dispatch function.
            topk_weights: `[num_tokens, num_topk]` with `torch.float`, the tokens' top-k weights for reducing to its original ranks.
            config: the performance tuning config.
            previous_event: the event to wait before actually executing the kernel.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            allocate_on_comm_stream: control whether all the allocated tensors' ownership to be on the communication stream.

        Returns:
            recv_x: the reduced token from its dispatched ranks.
            recv_topk_weights: the reduced top-k weights from its dispatch ranks.
            event: the event after executing the kernel (valid only if `async_finish` is set).
        """
        # Default config
        config = self.get_combine_config(self.group_size) if config is None else config

        # Set for the duration of one call by combine_gather; see dispatch for why the fused
        # arguments travel this way instead of in combine's signature.
        gather_index, gather_topk_ids, gather_weights, out, out_topk_weights = (
            self._fused_gather if self._fused_gather is not None else (None,) * 5
        )

        # Internode
        if self.runtime.get_num_rdma_ranks() > 1:
            if self._fused_gather is not None:
                if x.dtype != torch.bfloat16 or bias is not None:
                    raise NotImplementedError("internode combine_gather requires BF16 without bias")
                if topk_weights is not None and (
                    topk_weights.dtype != torch.float32
                    or topk_weights.dim() != 1
                    or topk_weights.size(0) != x.size(0)
                ):
                    raise ValueError(
                        "internode combine_gather topk_weights must be FP32 [x.size(0)] weight gradients"
                    )
                if gather_index is None or gather_topk_ids is None or gather_weights is None:
                    raise ValueError("internode combine_gather requires indices, top-k IDs and forward weights")
            return self.internode_combine(
                x, handle, topk_weights, bias, config, previous_event, async_finish, allocate_on_comm_stream
            )

        # NOTES: the second `_` is for the sending side, so we should use the third one
        rank_prefix_matrix, _, channel_prefix_matrix, src_idx, is_recv_token_in_rank, send_head = handle
        bias_0, bias_1 = Buffer._unpack_bias(bias)

        # Launch the kernel
        recv_x, recv_topk_weights, event = self.runtime.intranode_combine(
            x,
            topk_weights,
            bias_0,
            bias_1,
            src_idx,
            rank_prefix_matrix,
            channel_prefix_matrix,
            send_head,
            config,
            getattr(previous_event, "event", None),
            async_finish,
            allocate_on_comm_stream,
            gather_index,
            gather_topk_ids,
            gather_weights,
            out,
            out_topk_weights,
        )
        return recv_x, recv_topk_weights, EventOverlap(event)

    def dispatch_scatter(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        scatter_x: torch.Tensor,
        scatter_output_index: torch.Tensor,
        scatter_x_scales: Optional[torch.Tensor] = None,
        scatter_m_indices: Optional[torch.Tensor] = None,
        scatter_topk_weights: Optional[torch.Tensor] = None,
        drop_on_overflow: bool = False,
        scatter_stats: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """Dispatch that also writes the expert-major layout, replacing a separate ep_scatter.
        Internode supports BF16 with host counts or CUDA-graph-compatible `num_worst_tokens`,
        plus optional fixed-capacity overflow, without scales. With a forward `handle`, pass only
        the new payload and existing scatter buffers: cached replay reuses
        `scatter_output_index` and must not be given top-k tensors, `scatter_m_indices` or
        `scatter_topk_weights`. Read the payload from `scatter_x`, not the returned flat `recv_x`,
        which is not populated. Up to 64 experts per rank and K <= 64 are supported; use K <= 8
        above eight RDMA ranks.
        With num_worst_tokens size scatter_x for `num_worst_tokens * num_topk` plus per-expert
        alignment slack; without it the buffers are grown from the host-synced counts.

        `scatter_topk_weights` is an FP32 `[scatter_x.size(0)]` buffer that receives one routing
        weight per expert-major row, in the same row order as `scatter_x`; alignment padding reads 0.

        With `drop_on_overflow`, `scatter_x.size(0)` is a fixed capacity: routes that do not fit
        are dropped (their `scatter_output_index` entry becomes -1 and their weight 0) while the
        buffer keeps its address and shape. `scatter_stats` receives int32 `[4, num_local_experts]`:
        first row, kept valid tokens, padded rows, and pre-truncation required rows."""
        assert self._fused_scatter is None, "dispatch_scatter is not re-entrant"
        self._fused_scatter = (
            scatter_x,
            scatter_x_scales,
            scatter_output_index,
            scatter_m_indices,
            drop_on_overflow,
            scatter_stats,
            scatter_topk_weights,
        )
        try:
            return self.dispatch(x, **kwargs)
        finally:
            self._fused_scatter = None

    def combine_gather(
        self,
        x: torch.Tensor,
        handle: Tuple,
        gather_index: torch.Tensor,
        gather_topk_ids: torch.Tensor,
        gather_weights: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        out_topk_weights: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """Combine that reduces the expanded MoE output itself, replacing a separate ep_gather.
        `x` has one row per (token, k); k with `gather_topk_ids[k] < 0` is skipped.

        Internode supports BF16 forward, routing-weight gradients and caller-owned outputs.
        Bias remains unsupported on the internode path.
        A `topk_weights` passed through `**kwargs` carries a weight *gradient* here, not a
        forward weight: it must be FP32 `[x.size(0)]`, one value per `x` row in the same row
        order as `dispatch_scatter`'s `scatter_topk_weights`, picked up through `gather_index`
        exactly like `x` itself. The reduction returns `[num_source_tokens, num_topk]` in
        original-token order, with the same row count as `recv_x` / `out`; its row count is
        independent of the expanded `x.size(0)`. This transports externally computed routing
        weight gradients; it is not a `torch.autograd` wrapper.

        `out` / `out_topk_weights` are caller-owned destinations written in place; the returned
        tensors then share their storage, so no result buffer is allocated or copied."""
        assert self._fused_gather is None, "combine_gather is not re-entrant"
        self._fused_gather = (gather_index, gather_topk_ids, gather_weights, out, out_topk_weights)
        try:
            return self.combine(x, handle, **kwargs)
        finally:
            self._fused_gather = None

    # noinspection PyTypeChecker
    def internode_dispatch(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        handle: Optional[Tuple] = None,
        num_tokens_per_rank: Optional[torch.Tensor] = None,
        num_tokens_per_rdma_rank: Optional[torch.Tensor] = None,
        is_token_in_rank: Optional[torch.Tensor] = None,
        num_tokens_per_expert: Optional[torch.Tensor] = None,
        topk_idx: Optional[torch.Tensor] = None,
        topk_weights: Optional[torch.Tensor] = None,
        expert_alignment: int = 1,
        config: Optional[Config] = None,
        previous_event: Optional[EventOverlap] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
        num_worst_tokens: int = 0,
    ) -> Tuple[
        Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        List[int],
        Tuple,
        EventOverlap,
    ]:
        """
        Internode dispatch implementation, for more details, please refer to the `dispatch` docs.
        Normally, you should not directly call this function.
        """
        assert config is not None

        # Launch the kernel with cached or non-cached mode
        x, x_scales = x if isinstance(x, tuple) else (x, None)
        scatter_x, _, scatter_index, scatter_m, drop_on_overflow, scatter_stats, scatter_weights = (
            self._fused_scatter or (None, None, None, None, False, None, None)
        )
        if handle is not None:
            assert topk_idx is None and topk_weights is None
            (
                is_token_in_rank,
                rdma_channel_prefix_matrix,
                gbl_channel_prefix_matrix,
                recv_rdma_channel_prefix_matrix,
                recv_rdma_rank_prefix_sum,
                recv_gbl_channel_prefix_matrix,
                recv_gbl_rank_prefix_sum,
                recv_src_meta,
                send_rdma_head,
                send_nvl_head,
            ) = handle
            num_recv_tokens = recv_src_meta.size(0)
            num_rdma_recv_tokens = send_nvl_head.size(0)
            recv_x, recv_x_scales, _, _, _, _, _, _, _, _, _, _, _, _, event = (
                self.runtime.internode_dispatch(
                    x,
                    x_scales,
                    topk_idx,
                    topk_weights,
                    None,
                    None,
                    is_token_in_rank,
                    None,
                    num_recv_tokens,
                    num_rdma_recv_tokens,
                    rdma_channel_prefix_matrix,
                    recv_rdma_rank_prefix_sum,
                    gbl_channel_prefix_matrix,
                    recv_gbl_rank_prefix_sum,
                    expert_alignment,
                    num_worst_tokens,
                    config,
                    getattr(previous_event, "event", None),
                    async_finish,
                    allocate_on_comm_stream,
                    # Cached replay writes only payload rows; forward owns all routing metadata.
                    scatter_x, scatter_index, None, None, drop_on_overflow, scatter_stats,
                )
            )
            return (
                (recv_x, recv_x_scales) if x_scales is not None else recv_x,
                None,
                None,
                None,
                None,
                EventOverlap(event),
            )
        else:
            assert (
                num_tokens_per_rank is not None
                and is_token_in_rank is not None
                and num_tokens_per_expert is not None
            )
            (
                recv_x,
                recv_x_scales,
                recv_topk_idx,
                recv_topk_weights,
                num_recv_tokens_per_expert_list,
                rdma_channel_prefix_matrix,
                gbl_channel_prefix_matrix,
                recv_rdma_channel_prefix_matrix,
                recv_rdma_rank_prefix_sum,
                recv_gbl_channel_prefix_matrix,
                recv_gbl_rank_prefix_sum,
                recv_src_meta,
                send_rdma_head,
                send_nvl_head,
                event,
            ) = self.runtime.internode_dispatch(
                x,
                x_scales,
                topk_idx,
                topk_weights,
                num_tokens_per_rank,
                num_tokens_per_rdma_rank,
                is_token_in_rank,
                num_tokens_per_expert,
                0,
                0,
                None,
                None,
                None,
                None,
                expert_alignment,
                num_worst_tokens,
                config,
                getattr(previous_event, "event", None),
                async_finish,
                allocate_on_comm_stream,
                scatter_x, scatter_index, scatter_m, scatter_weights,
                drop_on_overflow, scatter_stats,
            )
            handle = (
                is_token_in_rank,
                rdma_channel_prefix_matrix,
                gbl_channel_prefix_matrix,
                recv_rdma_channel_prefix_matrix,
                recv_rdma_rank_prefix_sum,
                recv_gbl_channel_prefix_matrix,
                recv_gbl_rank_prefix_sum,
                recv_src_meta,
                send_rdma_head,
                send_nvl_head,
            )
            return (
                (recv_x, recv_x_scales) if x_scales is not None else recv_x,
                recv_topk_idx,
                recv_topk_weights,
                num_recv_tokens_per_expert_list,
                handle,
                EventOverlap(event),
            )

    # noinspection PyTypeChecker
    def internode_combine(
        self,
        x: torch.Tensor,
        handle: Union[tuple, list],
        topk_weights: Optional[torch.Tensor] = None,
        bias: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]] = None,
        config: Optional[Config] = None,
        previous_event: Optional[EventOverlap] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], EventOverlap]:
        """
        Internode combine implementation, for more details, please refer to the `combine` docs.
        Normally, you should not directly call this function.
        """
        assert config is not None

        # Unpack handle and bias
        (
            is_combined_token_in_rank,
            _,
            _,
            rdma_channel_prefix_matrix,
            rdma_rank_prefix_sum,
            gbl_channel_prefix_matrix,
            gbl_rank_prefix_sum,
            src_meta,
            send_rdma_head,
            send_nvl_head,
        ) = handle
        bias_0, bias_1 = Buffer._unpack_bias(bias)

        # Launch the kernel
        combined_x, combined_topk_weights, event = self.runtime.internode_combine(
            x,
            topk_weights,
            bias_0,
            bias_1,
            src_meta,
            is_combined_token_in_rank,
            rdma_channel_prefix_matrix,
            rdma_rank_prefix_sum,
            gbl_channel_prefix_matrix,
            gbl_rank_prefix_sum,
            send_rdma_head,
            send_nvl_head,
            config,
            getattr(previous_event, "event", None),
            async_finish,
            allocate_on_comm_stream,
            *(self._fused_gather if self._fused_gather is not None else (None,) * 5),
        )
        return combined_x, combined_topk_weights, EventOverlap(event)

    def clean_low_latency_buffer(
        self, num_max_dispatch_tokens_per_rank: int, hidden: int, num_experts: int,
        quant_group_size: int = 0, num_topk: int = 8
    ) -> None:
        """
        As low-latency kernels require part of the buffer to be zero-initialized, so it is vital to clean the buffer
            if the buffer is dirty at some time.
        For example, after running the normal dispatch/combine, you must run this function before executing any
            low-latency kernel.

        Arguments:
            num_max_dispatch_tokens_per_rank: the maximum number of tokens to dispatch, all the ranks must hold the same value.
            hidden: the hidden dimension of each token.
            num_experts: the number of all experts.
            quant_group_size: the group size if use quant.
            num_topk: the top-k used by the following low-latency dispatch/combine. Must match, because the
                layered low-latency buffer layout depends on it.
        """
        self.runtime.clean_low_latency_buffer(
            num_max_dispatch_tokens_per_rank, hidden, num_experts, quant_group_size, num_topk
        )

    def _resolve_low_latency_route(
        self,
        emit_telemetry: bool = False,
        quant_group_size: int = 128,
    ) -> LowLatencyRouteMode:
        """Resolve the public backend switches to one explicit handle route."""

        opt_requested = self._low_latency_opt_requested
        develop_requested = self._low_latency_develop_requested
        test_forced_route = self._low_latency_test_forced_route
        if test_forced_route:
            if not _get_env_bool(
                    "DEEPEP_TEST_ALLOW_FORCE_ROUTE_MODE", False):
                raise ValueError(
                    "DEEPEP_TEST_FORCE_ROUTE_MODE requires "
                    "DEEPEP_TEST_ALLOW_FORCE_ROUTE_MODE=1")
            try:
                forced_mode = (
                    LowLatencyRouteMode(int(test_forced_route))
                    if test_forced_route.lstrip("-").isdigit()
                    else LowLatencyRouteMode[test_forced_route.upper()]
                )
            except (KeyError, ValueError) as exc:
                raise ValueError(
                    "invalid DEEPEP_TEST_FORCE_ROUTE_MODE="
                    f"{test_forced_route!r}") from exc
            allowed_forced_modes = {
                LowLatencyRouteMode.DEVELOP_ADAPTIVE,
            }
            if forced_mode not in allowed_forced_modes:
                raise ValueError(
                    f"test-only forced route {forced_mode.name} is not allowed")
            if not develop_requested or opt_requested:
                raise ValueError(
                    "test-only forced Develop routes require DEVELOP=1 and OPT=0")
            if emit_telemetry and _get_env_bool(
                    "DEEPEP_TEST_LL_ROUTE_TELEMETRY", False):
                print(
                    "DEEPEP_LL_ROUTE "
                    f"selected_mode={forced_mode.name} "
                    f"policy_mode={forced_mode.name} "
                    "reason=test_only_forced_route",
                    flush=True,
                )
            return forced_mode

        reason = "legacy_environment"
        policy_mode = LowLatencyRouteMode.LEGACY_ENV
        if opt_requested:
            route_mode = LowLatencyRouteMode.LAYERED_OPT
            reason = (
                "explicit_layered_opt_conflict_fallback"
                if develop_requested else "explicit_layered_opt")
        elif develop_requested:
            policy_mode = LowLatencyRouteMode.DEVELOP_ADAPTIVE
            if self.group_size <= 8:
                route_mode = LowLatencyRouteMode.LAYERED_OPT
                reason = "single_node_layered_opt"
            else:
                route_mode = LowLatencyRouteMode.DEVELOP_ADAPTIVE
                reason = "cpp_record_limit_auto_develop"
        else:
            route_mode = LowLatencyRouteMode.LEGACY_ENV

        # Develop supports per-channel (0) and 128-wide group quantization.
        # Keep any other layout out of the native path and fail closed to
        # canonical layered_opt dense.
        if (quant_group_size not in (0, 128) and
                route_mode not in (LowLatencyRouteMode.LEGACY_ENV,
                                   LowLatencyRouteMode.LAYERED_OPT)):
            policy_mode = route_mode
            route_mode = LowLatencyRouteMode.LAYERED_OPT
            reason = "unsupported_quant_group_size_canonical_dense"

        if emit_telemetry and _get_env_bool(
                "DEEPEP_TEST_LL_ROUTE_TELEMETRY", False):
            print(
                "DEEPEP_LL_ROUTE "
                f"selected_mode={route_mode.name} "
                f"policy_mode={policy_mode.name} "
                f"reason={reason}",
                flush=True,
            )
        return route_mode

    # noinspection PyTypeChecker
    def low_latency_dispatch(self, x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]], topk_idx: torch.Tensor, topk_weight: torch.Tensor,
                             num_max_dispatch_tokens_per_rank: int, num_experts: int,
                             quant_type: int = 1, quant_group_size: int = 0, fp8_round_scale: bool = False,
                             async_finish: bool = False, return_recv_hook: bool = False, x_scales: Optional[torch.Tensor] = None,
                             ll_route_hint: RouteHint = None) -> \
            Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor, Tuple, EventOverlap, Callable]:
        """
        A low-latency implementation for dispatching with IBGDA.
        This kernel requires all the ranks (no matter intranode or internode) should be visible via RDMA
            (specifically, IBGDA must be enabled).
        Warning: as there are only two buffers, and the returned tensors reuse the buffer, you cannot hold more than 2
            low-latency kernels' result tensors at a single moment.

        Arguments:
            x: `torch.Tensor` with `torch.bfloat16`, shaped as `[num_tokens, hidden]`, only several hidden shapes are
                supported. The number of tokens to be dispatched must be less than `num_max_dispatch_tokens_per_rank`.
            topk_idx: `torch.Tensor` with `deep_ep.topk_idx_t` (typically `torch.int64`), shaped as `[num_tokens, num_topk]`,
                only several top-k shapes are supported. `-1` indices (not selecting any expert) are supported.
            topk_weight: `torch.Tensor` with `torch.float`, shaped as `[num_tokens, num_topk]`,
            num_max_dispatch_tokens_per_rank: the maximum number of tokens to dispatch, all the ranks must hold the same value.
            num_experts: the number of all experts.
            量化配置
            quant_type:          int 量化类型枚举
                                 0 -> None          不量化，保持原始精度
                                 1 -> Int8          使用 INT8 对称量化
                                 2 -> FP8_E4M3      使用 FP8 E4M3 格式 (__HIP_E4M3_FNUZ)
                                 3 -> FP8_UE8M0     使用 DeepSeekV3.1 提出的 UE8M0 格式 (仅支持round_scale=True)
                                 4 -> FP8_E5M2      使用 FP8 E5M2 格式 (__HIP_E5M2_FNUZ)
            quant_group_size:    int 量化分组大小
                                 0  -> 逐token量化 (per-channel) 
                                 128-> 每 128 元素一组 (per-group) 量化
            fp8_round_scale:     bool 是否将 FP8 缩放因子取整为 2 的幂
                                 true  -> 缩放因子 = 2^k，硬件零开销
                                 false -> 缩放因子 = 任意浮点，精度更高
            异步配置
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            return_recv_hook: return a receiving hook if set. If set, the kernel will just do the RDMA request issues,
                but **without actually receiving the data**. You must call the received hook to make sure the data's arrival.
                If you do not set this flag, the kernel will ensure the data's arrival.
        Returns:
            recv_x: a tensor or tuple with received tokens for each expert.
                - packed_recv_x:
                     存储接收到的 Token 数据，形状为
                     `[num_local_experts, num_ranks * num_max_dispatch_tokens_per_rank, hidden]`。
                     数据类型取决于 quant_type：
                      quant_type == 1 -> torch.int8
                         quant_type == 2 -> torch.float8_e4m3fnuz
                         quant_type == 3 -> torch.float8_e4m3fnuz (UE8M0 使用 E4M3 格式存储)
                         quant_type == 4 -> torch.float8_e5m2fnuz
                         其他 (非量化)   -> torch.bfloat16
                - packed_recv_x_scales (可选):
                     仅在 quant_type > 0 时存在，存储量化的 Scale 值。
                     形状为 `[num_local_experts, num_ranks * num_max_dispatch_tokens_per_rank, scales_col_size]`。
                     - 当 quant_type == 3 (UE8M0) 时:
                         scales_col_size = hidden // 512
                         数据类型为 torch.int (内部打包存储 4-bit scale)。
                         *注意：此模式强制要求 fp8_round_scale=True 且 group_size=128。
                     - 当 quant_type == 1, 2, 4 时:
                         scales_col_size = hidden // 128 (若使用 group_size) 或 1 (per-channel)。
                         数据类型为 torch.float32。
                Moreover, not all tokens are valid, only some of the `num_max_dispatch_tokens_per_rank * num_ranks` are,
                as we do not synchronize CPU received count with GPU (also not incompatible with CUDA graph if synced).
            recv_count: a tensor shaped `[num_local_experts]` with type `torch.int`, indicating how many tokens each
                expert receives. As mentioned before, not all tokens are valid in `recv_x`.
            handle: the communication handle to be used in the `low_latency_combine` function.
            event: the event after executing the kernel (valid only if `async_finish` is set).
            hook: the receiving hook function (valid only if `return_recv_hook` is set).
        """
        # Compatibility-only argument: production routing is owned by the
        # C++ hardware cost model and never requires caller TopK pre-analysis.
        _ = ll_route_hint
        dispatch_mode = combine_mode = self._resolve_low_latency_route(
            emit_telemetry=True, quant_group_size=quant_group_size)
        if self._low_latency_test_force_combine_opt:
            if not _get_env_bool(
                    "DEEPEP_TEST_ALLOW_FORCE_ROUTE_MODE", False):
                raise ValueError(
                    "DEEPEP_TEST_FORCE_COMBINE_LAYERED_OPT requires "
                    "DEEPEP_TEST_ALLOW_FORCE_ROUTE_MODE=1")
            if dispatch_mode != LowLatencyRouteMode.DEVELOP_ADAPTIVE:
                raise ValueError(
                    "test-only Combine Opt requires Develop Dispatch")
            combine_mode = LowLatencyRouteMode.LAYERED_OPT
        # Every layered_develop route is deliberately recv-hook=False only.
        # Fail closed before reaching the native Develop assertion when a
        # recv hook is requested together with an admitted Develop route.
        if (return_recv_hook and
                dispatch_mode not in (LowLatencyRouteMode.LEGACY_ENV,
                                      LowLatencyRouteMode.LAYERED_OPT)):
            dispatch_mode = combine_mode = LowLatencyRouteMode.LAYERED_OPT

        packed_recv_x, packed_recv_x_scales, packed_recv_count, packed_recv_src_info, packed_recv_weights_info, recv_token_unique_counter, recv_token_meta, recv_node_topk_froward_rank_mask, recv_node_tokens, packed_recv_layout_range, event, hook = \
            self.runtime.low_latency_dispatch(x, topk_idx, topk_weight,
                                              num_max_dispatch_tokens_per_rank, num_experts,
                                              quant_type, quant_group_size, fp8_round_scale,
                                              async_finish, return_recv_hook, x_scales,
                                              int(dispatch_mode))
        handle = (packed_recv_src_info, packed_recv_weights_info, recv_token_unique_counter, recv_token_meta, recv_node_topk_froward_rank_mask, recv_node_tokens, packed_recv_layout_range, num_max_dispatch_tokens_per_rank, x.size(1), num_experts, int(dispatch_mode), int(combine_mode))
        tensors_to_record = (x, x_scales, topk_idx, topk_weight,
                             packed_recv_x, packed_recv_x_scales, packed_recv_count,
                             packed_recv_src_info, packed_recv_layout_range)

        recv_x = (packed_recv_x, packed_recv_x_scales) if (quant_type > 0) else packed_recv_x
        return recv_x, packed_recv_count, handle, EventOverlap(event, tensors_to_record if async_finish else None), hook

    def low_latency_combine(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor, handle: tuple,
                            # combine sbo params
                            packed_recv_count: torch.Tensor = None, comp_signal: torch.Tensor = None,
                            block_m: int = -1, threshold: int = -1, num_sms: int = -1,
                            use_logfmt: bool = False,
                            zero_copy: bool = False, async_finish: bool = False,
                            return_recv_hook: bool = False, out: Optional[torch.Tensor] = None,
                            combine_wait_recv_cost_stats: Optional[torch.Tensor] = None,
                            ll_route_hint: RouteHint = None) -> \
            Tuple[torch.Tensor, EventOverlap, Callable]:
        """
        A low-latency implementation for combining tokens (reduce **with weights**) with IBGDA.
        This kernel requires all the ranks (no matter intranode or internode) should be visible via RDMA
            (specifically, IBGDA must be enabled).
        Even for ranks in the same node, NVLink are fully disabled for simplicity.
        Warning: as there are only two buffers, and the returned tensors reuse the buffer, you can not hold more than 2
            low-latency kernels' result tensor at a single moment.

        Arguments:
            x: `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden]` with `torch.bfloat16`,
                the local calculated tokens to be sent to this original rank and reduced.
            topk_idx: `[num_combined_tokens, num_topk]` with `torch.int64`, the expert indices selected by the dispatched
                tokens. `-1` indices (not selecting any expert) are supported. Note that, `num_combined_tokens` equals
                to the number of dispatched tokens.
            topk_weights: `[num_combined_tokens, num_topk]` with `torch.float`, the expert weights selected by the dispatched
                tokens. The received tokens will be reduced with the weights in this tensor.
            handle: the communication handle given by the `dispatch` function.
            zero_copy: whether the tensor is already copied into the RDMA buffer, should be cooperative
                with `get_next_low_latency_combine_buffer`.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            return_recv_hook: return a receiving hook if set. If set, the kernel will just do the RDMA request issues,
                but **without actually receiving the data**. You must call the received hook to make sure the data's arrival.
                If you not set this flag, the kernel will ensure the data's arrival.
            use_logfmt: whether to use an internal "LogFMT with dynamic per-64-channel cast" format (10 bits).
            out: the in-place output tensor, if set, the kernel will write the result to this tensor and return it directly.
            combine_wait_recv_cost_stats: a cumulative time spent waiting to receive each token tensor for statistics,
                which should have shape `[num_ranks, num_ranks]` and be typed as `torch.int64`.
                This is useful for detecting and pre-cisely localizing slow anomalies.
        Returns:
            combined_x: the reduced token tensor, with shape `[num_combined_tokens, num_topk]` and type `torch.bfloat16`.
            event: the event after executing the kernel (valid only if `async_finish` is set).
            hook: the receiving hook function (valid only if `return_recv_hook` is set).
        """
        # Retained only so callers built against the current ci-release API do
        # not fail with TypeError. The dispatch handle remains authoritative.
        _ = ll_route_hint
        if len(handle) == 10:
            # Handles produced by older wheels retain their environment route.
            src_info, weight_info, recv_token_unique_counter, recv_token_meta, recv_node_topk_froward_rank_mask, recv_node_tokens, layout_range, num_max_dispatch_tokens_per_rank, hidden, num_experts = handle
            dispatch_mode = combine_mode = LowLatencyRouteMode.LEGACY_ENV
        elif len(handle) == 11:
            src_info, weight_info, recv_token_unique_counter, recv_token_meta, recv_node_topk_froward_rank_mask, recv_node_tokens, layout_range, num_max_dispatch_tokens_per_rank, hidden, num_experts, route_mode = handle
            dispatch_mode = combine_mode = LowLatencyRouteMode(route_mode)
        elif len(handle) == 12:
            src_info, weight_info, recv_token_unique_counter, recv_token_meta, recv_node_topk_froward_rank_mask, recv_node_tokens, layout_range, num_max_dispatch_tokens_per_rank, hidden, num_experts, dispatch_mode, combine_mode = handle
            dispatch_mode = LowLatencyRouteMode(dispatch_mode)
            combine_mode = LowLatencyRouteMode(combine_mode)
        else:
            raise ValueError(f"Unexpected low-latency handle length: {len(handle)}")
        if (return_recv_hook and
                combine_mode not in (
                    LowLatencyRouteMode.LEGACY_ENV,
                    LowLatencyRouteMode.LAYERED_OPT)):
            raise AssertionError(
                "layered_develop combine does not support return_recv_hook=True")
        combined_x, event, hook = self.runtime.low_latency_combine(x, topk_idx, topk_weights, src_info,  weight_info, recv_token_unique_counter, recv_token_meta, recv_node_topk_froward_rank_mask, recv_node_tokens, layout_range,
                                                                   packed_recv_count, comp_signal, block_m, threshold, num_sms,
                                                                   combine_wait_recv_cost_stats, 
                                                                   num_max_dispatch_tokens_per_rank, num_experts,
                                                                   use_logfmt, zero_copy, async_finish, return_recv_hook, out,
                                                                   int(combine_mode))
        tensors_to_record = (x, topk_idx, topk_weights, src_info, layout_range, combined_x,
                             packed_recv_count, comp_signal)
        return combined_x, EventOverlap(event, tensors_to_record if async_finish else None), hook

    def get_next_low_latency_combine_buffer(self, handle: object):
        """
        Get the raw registered RDMA buffer tensor for next low-latency combine, so that the next combine kernel can skip the copying.

        Arguments:
            handle: the communication handle given by the `dispatch` function.

        Returns:
            buffer: the raw RDMA low-latency buffer as a BF16 PyTorch tensor with shape
                `[num_local_experts, num_ranks * num_max_dispatch_tokens_per_rank, hidden]`, you should fill this buffer
                by yourself.
        """
        if len(handle) == 12:
            src_info, weight_info, recv_token_unique_counter, recv_token_meta, recv_node_topk_froward_rank_mask, recv_node_tokens, layout_range, num_max_dispatch_tokens_per_rank, hidden, num_experts, _, _ = handle
        elif len(handle) == 11:
            src_info, weight_info, recv_token_unique_counter, recv_token_meta, recv_node_topk_froward_rank_mask, recv_node_tokens, layout_range, num_max_dispatch_tokens_per_rank, hidden, num_experts, _ = handle
        elif len(handle) == 10:
            src_info, weight_info, recv_token_unique_counter, recv_token_meta, recv_node_topk_froward_rank_mask, recv_node_tokens, layout_range, num_max_dispatch_tokens_per_rank, hidden, num_experts = handle
        else:
            raise ValueError(f"Unexpected low-latency handle length: {len(handle)}")
        return self.runtime.get_next_low_latency_combine_buffer(num_max_dispatch_tokens_per_rank, hidden, num_experts)
