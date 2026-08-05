# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
# Standard
from unittest.mock import Mock, patch
import random

# Third Party
from lmcache.v1.memory_management import MemoryFormat, PinMemoryAllocator

# TODO (gingfung): once we have sglang kernel, re-enable test_sglang_connector_with_gpu_and_mla
from lmcache_tests.v1.test_gpu_connector import (
    test_batched_layerwise_vllm_paged_connector_with_gpu as original_test_batched_layerwise_vllm_paged_connector_with_gpu,
)
from lmcache_tests.v1.test_gpu_connector import (
    test_layerwise_vllm_paged_connector_with_gpu as original_test_layerwise_vllm_paged_connector_with_gpu,
)
from lmcache_tests.v1.test_gpu_connector import (
    test_vllm_paged_connector_v2_to_gpu_bench as original_test_vllm_paged_connector_v2_to_gpu_bench,
)
import pytest
import torch

# First Party
from lmcache_ascend.v1.npu_connector.npu_connectors import (
    SGLangLayerwiseNPUConnector,
    VLLMPagedMemLayerwiseNPUConnector,
    VLLMPagedMemNPUConnectorV2,
)
from lmcache_ascend.v1.npu_connector.utils import (
    permute_kv_caches_to_contiguous as ascend_permute_kv_caches_to_contiguous,
)
from tests.v1.utils import (
    check_paged_kv_cache_equal,
    check_sglang_npu_kv_cache_equal,
    generate_mla_kv_cache,
    generate_sglang_npu_kv_cache,
)
import lmcache_ascend.c_ops as lmc_ops


@pytest.mark.parametrize("use_npu", [True])
@pytest.mark.parametrize(
    "gpu_kv_format",
    [
        lmc_ops.GPUKVFormat.NL_X_TWO_NB_BS_NH_HS,  # vllm non-MLA flash attention
    ],
)
def test_layerwise_vllm_paged_connector_with_npu(use_npu, gpu_kv_format):
    target_patch = (
        "lmcache_tests.v1.test_gpu_connector.VLLMPagedMemLayerwiseGPUConnector"
    )

    with patch(target_patch, new=VLLMPagedMemLayerwiseNPUConnector):
        original_test_layerwise_vllm_paged_connector_with_gpu(use_npu, gpu_kv_format)


@pytest.mark.parametrize("use_npu", [True])
def test_batched_layerwise_vllm_paged_connector_with_npu(use_npu):
    target_patch = (
        "lmcache_tests.v1.test_gpu_connector.VLLMPagedMemLayerwiseGPUConnector"
    )

    with patch(target_patch, new=VLLMPagedMemLayerwiseNPUConnector):
        original_test_batched_layerwise_vllm_paged_connector_with_gpu(use_npu)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_layerwise_vllm_paged_connector_with_mla(
    monkeypatch, dtype, slot_dtype
):
    # LMCache-Ascend applies this runtime patch when imported by vLLM. Apply
    # it explicitly here because this connector-only test has no vLLM process.
    monkeypatch.setattr(
        "lmcache.v1.gpu_connector.gpu_connectors."
        "permute_kv_caches_to_contiguous",
        ascend_permute_kv_caches_to_contiguous,
    )
    num_blocks = 64
    block_size = 16
    num_layers = 2
    num_kv_heads = 1
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    hidden_dim = kv_lora_rank + qk_rope_head_dim
    num_tokens = 300
    chunk_size = 128
    device = "npu"

    allocator = PinMemoryAllocator(64 * 1024 * 1024)
    kv_cache_src = generate_mla_kv_cache(
        num_blocks=num_blocks,
        device=device,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        block_size=block_size,
        dtype=dtype,
    )
    kv_cache_dst = generate_mla_kv_cache(
        num_blocks=num_blocks,
        device=device,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        block_size=block_size,
        dtype=dtype,
    )
    slot_mapping = torch.tensor(
        random.sample(range(num_blocks * block_size), num_tokens),
        device=device,
        dtype=slot_dtype,
    )

    connector = VLLMPagedMemLayerwiseNPUConnector(
        hidden_dim,
        num_layers,
        use_gpu=True,
        chunk_size=chunk_size,
        dtype=dtype,
        device=device,
        use_mla=True,
    )
    connector_dst = VLLMPagedMemLayerwiseNPUConnector(
        hidden_dim,
        num_layers,
        use_gpu=True,
        chunk_size=chunk_size,
        dtype=dtype,
        device=device,
        use_mla=True,
    )

    starts = list(range(0, num_tokens, chunk_size))
    ends = [min(start + chunk_size, num_tokens) for start in starts]
    memory_objs = [
        [
            allocator.allocate(
                connector.get_shape(end - start),
                dtype,
                fmt=MemoryFormat.KV_MLA_FMT,
            )
            for start, end in zip(starts, ends, strict=False)
        ]
        for _ in range(num_layers)
    ]

    store_generator = connector.batched_from_gpu(
        memory_objs,
        starts,
        ends,
        kvcaches=kv_cache_src,
        slot_mapping=slot_mapping,
        sync=True,
    )
    for _ in range(num_layers + 1):
        next(store_generator)

    load_consumer = connector_dst.batched_to_gpu(
        starts,
        ends,
        kvcaches=kv_cache_dst,
        slot_mapping=slot_mapping,
        sync=True,
    )
    next(load_consumer)
    for memory_objs_layer in memory_objs:
        load_consumer.send(memory_objs_layer)
    next(load_consumer)
    torch.npu.synchronize()
    connector_dst._reap_completed_load_transfers()

    check_paged_kv_cache_equal(
        kv_cache_src,
        kv_cache_dst,
        slot_mapping,
        num_heads=num_kv_heads,
        head_size=kv_lora_rank,
        kv_format=3,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
    )

    for memory_objs_layer in memory_objs:
        for memory_obj in memory_objs_layer:
            memory_obj.ref_count_down()
    assert allocator.memcheck()
    assert connector.gpu_buffer_allocator is not None
    assert connector.gpu_buffer_allocator.memcheck()
    assert connector_dst.gpu_buffer_allocator is not None
    assert connector_dst.gpu_buffer_allocator.memcheck()
    allocator.close()


def test_layerwise_mla_load_retains_async_cpu_memory(monkeypatch):
    """An async H2D must own CPU chunks until its completion event fires."""
    monkeypatch.setattr(
        "lmcache.v1.gpu_connector.gpu_connectors."
        "permute_kv_caches_to_contiguous",
        ascend_permute_kv_caches_to_contiguous,
    )
    num_blocks = 8
    block_size = 16
    num_layers = 1
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    hidden_dim = kv_lora_rank + qk_rope_head_dim
    num_tokens = 64
    chunk_size = 32

    allocator = PinMemoryAllocator(8 * 1024 * 1024)
    kv_caches = generate_mla_kv_cache(
        num_blocks=num_blocks,
        device="npu",
        num_layers=num_layers,
        num_kv_heads=1,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        block_size=block_size,
        dtype=torch.bfloat16,
    )
    connector = VLLMPagedMemLayerwiseNPUConnector(
        hidden_dim,
        num_layers,
        use_gpu=True,
        chunk_size=chunk_size,
        dtype=torch.bfloat16,
        device="npu",
        use_mla=True,
    )
    starts = [0, chunk_size]
    ends = [chunk_size, num_tokens]
    memory_objs = [
        allocator.allocate(
            connector.get_shape(end - start),
            torch.bfloat16,
            fmt=MemoryFormat.KV_MLA_FMT,
        )
        for start, end in zip(starts, ends, strict=True)
    ]
    assert all(memory_obj is not None for memory_obj in memory_objs)
    slot_mapping = torch.arange(num_tokens, dtype=torch.int32, device="npu")

    consumer = connector.batched_to_gpu(
        starts,
        ends,
        kvcaches=kv_caches,
        slot_mapping=slot_mapping,
        sync=True,
    )
    next(consumer)
    consumer.send(memory_objs)

    try:
        assert all(memory_obj.get_ref_count() == 2 for memory_obj in memory_objs)
    finally:
        for memory_obj in memory_objs:
            memory_obj.ref_count_down()
        next(consumer)
        torch.npu.synchronize()
        reap = getattr(connector, "_reap_completed_load_transfers", None)
        if reap is not None:
            reap()

    assert allocator.memcheck()
    assert connector.gpu_buffer_allocator is not None
    assert connector.gpu_buffer_allocator.memcheck()
    allocator.close()


@pytest.mark.parametrize(
    ("mode", "expected_call"),
    [("event", "wait_event"), ("stream", "wait_stream")],
)
def test_layerwise_mla_load_wait_mode(monkeypatch, mode, expected_call):
    """The MLA-only switch selects the dependency without changing fences."""
    monkeypatch.setenv("LMCACHE_ASCEND_MLA_LOAD_WAIT_MODE", mode)
    connector = VLLMPagedMemLayerwiseNPUConnector(
        576,
        1,
        use_gpu=False,
        use_mla=True,
        chunk_size=16,
        dtype=torch.bfloat16,
        device="npu",
    )
    current_stream = Mock()
    connector.load_stream = Mock()
    completion_event = Mock()

    connector._wait_for_mla_load(current_stream, completion_event)

    if expected_call == "wait_event":
        current_stream.wait_event.assert_called_once_with(completion_event)
        current_stream.wait_stream.assert_not_called()
    else:
        current_stream.wait_stream.assert_called_once_with(connector.load_stream)
        current_stream.wait_event.assert_not_called()


def test_layerwise_mla_load_retains_async_staging_buffer(monkeypatch):
    """The custom NPU allocator must not reuse in-flight load staging."""
    monkeypatch.setattr(
        "lmcache.v1.gpu_connector.gpu_connectors."
        "permute_kv_caches_to_contiguous",
        ascend_permute_kv_caches_to_contiguous,
    )
    num_blocks = 8
    block_size = 16
    num_layers = 1
    num_tokens = num_blocks * block_size
    chunk_size = 64
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    hidden_dim = kv_lora_rank + qk_rope_head_dim
    allocator = PinMemoryAllocator(8 * 1024 * 1024)
    kv_caches = generate_mla_kv_cache(
        num_blocks=num_blocks,
        device="npu",
        num_layers=num_layers,
        num_kv_heads=1,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        block_size=block_size,
        dtype=torch.bfloat16,
    )
    connector = VLLMPagedMemLayerwiseNPUConnector(
        hidden_dim,
        num_layers,
        use_gpu=True,
        chunk_size=chunk_size,
        dtype=torch.bfloat16,
        device="npu",
        use_mla=True,
    )
    starts = [0, chunk_size]
    ends = [chunk_size, num_tokens]
    memory_objs = [
        allocator.allocate(
            connector.get_shape(end - start),
            torch.bfloat16,
            fmt=MemoryFormat.KV_MLA_FMT,
        )
        for start, end in zip(starts, ends, strict=True)
    ]
    assert all(memory_obj is not None for memory_obj in memory_objs)
    slot_mapping = torch.arange(num_tokens, dtype=torch.int32, device="npu")
    consumer = connector.batched_to_gpu(
        starts,
        ends,
        kvcaches=kv_caches,
        slot_mapping=slot_mapping,
        sync=True,
    )
    next(consumer)
    consumer.send(memory_objs)
    for memory_obj in memory_objs:
        memory_obj.ref_count_down()
    next(consumer)

    assert connector.gpu_buffer_allocator is not None
    replacement = connector.gpu_buffer_allocator.allocate(
        connector.get_shape(num_tokens),
        torch.bfloat16,
        MemoryFormat.KV_MLA_FMT,
    )
    try:
        assert replacement is None
    finally:
        if replacement is not None:
            replacement.ref_count_down()
        torch.npu.synchronize()
        connector._reap_completed_load_transfers()

    assert allocator.memcheck()
    assert connector.gpu_buffer_allocator.memcheck()
    allocator.close()


def test_layerwise_mla_load_releases_ownership_on_submission_error(monkeypatch):
    """A failed async submission must release CPU and staging ownership."""
    monkeypatch.setattr(
        "lmcache.v1.gpu_connector.gpu_connectors."
        "permute_kv_caches_to_contiguous",
        ascend_permute_kv_caches_to_contiguous,
    )

    def fail_submission(*args, **kwargs):
        raise RuntimeError("injected MLA load submission failure")

    monkeypatch.setattr(
        lmc_ops,
        "batched_fused_single_layer_mla_load",
        fail_submission,
    )
    num_blocks = 4
    block_size = 16
    num_tokens = num_blocks * block_size
    hidden_dim = 512 + 64
    allocator = PinMemoryAllocator(8 * 1024 * 1024)
    kv_caches = generate_mla_kv_cache(
        num_blocks=num_blocks,
        device="npu",
        num_layers=1,
        num_kv_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_size=block_size,
        dtype=torch.bfloat16,
    )
    connector = VLLMPagedMemLayerwiseNPUConnector(
        hidden_dim,
        1,
        use_gpu=True,
        chunk_size=32,
        dtype=torch.bfloat16,
        device="npu",
        use_mla=True,
    )
    starts = [0, 32]
    ends = [32, num_tokens]
    memory_objs = [
        allocator.allocate(
            connector.get_shape(end - start),
            torch.bfloat16,
            fmt=MemoryFormat.KV_MLA_FMT,
        )
        for start, end in zip(starts, ends, strict=True)
    ]
    assert all(memory_obj is not None for memory_obj in memory_objs)
    consumer = connector.batched_to_gpu(
        starts,
        ends,
        kvcaches=kv_caches,
        slot_mapping=torch.arange(num_tokens, dtype=torch.int32, device="npu"),
        sync=True,
    )
    next(consumer)
    with pytest.raises(RuntimeError, match="injected MLA load"):
        consumer.send(memory_objs)

    torch.npu.synchronize()
    connector._reap_completed_load_transfers()
    assert all(memory_obj.get_ref_count() == 1 for memory_obj in memory_objs)
    assert connector.gpu_buffer_allocator is not None
    assert connector.gpu_buffer_allocator.memcheck()

    for memory_obj in memory_objs:
        memory_obj.ref_count_down()
    assert allocator.memcheck()
    allocator.close()


def test_layerwise_mla_load_releases_ownership_on_generator_close(monkeypatch):
    """Cancelling a partially submitted load must not leak its ownership."""
    monkeypatch.setattr(
        "lmcache.v1.gpu_connector.gpu_connectors."
        "permute_kv_caches_to_contiguous",
        ascend_permute_kv_caches_to_contiguous,
    )
    num_tokens = 64
    hidden_dim = 512 + 64
    allocator = PinMemoryAllocator(8 * 1024 * 1024)
    kv_caches = generate_mla_kv_cache(
        num_blocks=4,
        device="npu",
        num_layers=2,
        num_kv_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_size=16,
        dtype=torch.bfloat16,
    )
    connector = VLLMPagedMemLayerwiseNPUConnector(
        hidden_dim,
        2,
        use_gpu=True,
        chunk_size=32,
        dtype=torch.bfloat16,
        device="npu",
        use_mla=True,
    )
    starts = [0, 32]
    ends = [32, num_tokens]
    memory_objs = [
        allocator.allocate(
            connector.get_shape(end - start),
            torch.bfloat16,
            fmt=MemoryFormat.KV_MLA_FMT,
        )
        for start, end in zip(starts, ends, strict=True)
    ]
    assert all(memory_obj is not None for memory_obj in memory_objs)
    consumer = connector.batched_to_gpu(
        starts,
        ends,
        kvcaches=kv_caches,
        slot_mapping=torch.arange(num_tokens, dtype=torch.int32, device="npu"),
        sync=False,
    )
    next(consumer)
    consumer.send(memory_objs)
    consumer.close()

    torch.npu.synchronize()
    connector._reap_completed_load_transfers()
    assert all(memory_obj.get_ref_count() == 1 for memory_obj in memory_objs)
    assert connector.gpu_buffer_allocator is not None
    assert connector.gpu_buffer_allocator.memcheck()

    for memory_obj in memory_objs:
        memory_obj.ref_count_down()
    assert allocator.memcheck()
    allocator.close()


def test_layerwise_mla_load_coalesces_request_events(monkeypatch):
    """One layer-tail event must retain all non-fused request chunks."""
    monkeypatch.setattr(
        "lmcache.v1.gpu_connector.gpu_connectors."
        "permute_kv_caches_to_contiguous",
        ascend_permute_kv_caches_to_contiguous,
    )
    request_count = 3
    num_layers = 2
    tokens_per_request = 16
    hidden_dim = 512 + 64
    kv_caches = generate_mla_kv_cache(
        num_blocks=request_count,
        device="npu",
        num_layers=num_layers,
        num_kv_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_size=tokens_per_request,
        dtype=torch.bfloat16,
    )
    connector = VLLMPagedMemLayerwiseNPUConnector(
        hidden_dim,
        num_layers,
        use_gpu=True,
        chunk_size=tokens_per_request,
        dtype=torch.bfloat16,
        device="npu",
        use_mla=True,
    )
    allocator = PinMemoryAllocator(8 * 1024 * 1024)
    request_memory = []
    consumers = []
    for request_id in range(request_count):
        layers = []
        for layer_id in range(num_layers):
            memory_obj = allocator.allocate(
                connector.get_shape(tokens_per_request),
                torch.bfloat16,
                fmt=MemoryFormat.KV_MLA_FMT,
            )
            assert memory_obj is not None and memory_obj.tensor is not None
            memory_obj.tensor.fill_(request_id * num_layers + layer_id + 1)
            layers.append(memory_obj)
        request_memory.append(layers)
        begin = request_id * tokens_per_request
        consumer = connector.batched_to_gpu(
            [0],
            [tokens_per_request],
            kvcaches=kv_caches,
            slot_mapping=torch.arange(
                begin,
                begin + tokens_per_request,
                dtype=torch.int32,
                device="npu",
            ),
            sync=request_id == request_count - 1,
        )
        next(consumer)
        consumers.append(consumer)

    tail_fences = []
    original_tail_fence = connector._record_load_tail_fence

    def counted_tail_fence(memory_objs=None):
        event = original_tail_fence(memory_objs)
        tail_fences.append(event)
        return event

    monkeypatch.setattr(
        connector,
        "_record_load_tail_fence",
        counted_tail_fence,
    )

    for layer_id in range(num_layers):
        for request_id, consumer in enumerate(consumers):
            consumer.send([request_memory[request_id][layer_id]])
        assert len(tail_fences) == layer_id + 1
        with connector._pending_load_transfers_lock:
            event, retained = connector._pending_load_transfers[-1]
            assert event is tail_fences[-1]
            assert len(retained) == request_count
            assert not connector._unfenced_load_memory_objs

    for layers in request_memory:
        for memory_obj in layers:
            memory_obj.ref_count_down()
    for consumer in consumers:
        next(consumer)
    torch.npu.synchronize()
    connector._reap_completed_load_transfers()

    for layer_id, (key_cache, rope_cache) in enumerate(kv_caches):
        flat_key = key_cache.reshape(request_count * tokens_per_request, 512)
        flat_rope = rope_cache.reshape(request_count * tokens_per_request, 64)
        for request_id in range(request_count):
            begin = request_id * tokens_per_request
            end = begin + tokens_per_request
            expected = request_id * num_layers + layer_id + 1
            assert torch.all(flat_key[begin:end] == expected)
            assert torch.all(flat_rope[begin:end] == expected)

    assert allocator.memcheck()
    assert connector.gpu_buffer_allocator is not None
    assert connector.gpu_buffer_allocator.memcheck()
    allocator.close()


@pytest.mark.parametrize(
    "num_tokens", [1, 15, 16, 17, 255, 256, 257, 512, 5120, 7168]
)
def test_layerwise_mla_transfer_token_boundaries(monkeypatch, num_tokens):
    """MLA load/store must remain bit-exact at tile and chunk boundaries."""
    monkeypatch.setattr(
        "lmcache.v1.gpu_connector.gpu_connectors."
        "permute_kv_caches_to_contiguous",
        ascend_permute_kv_caches_to_contiguous,
    )
    block_size = 16
    num_blocks = max(1, (num_tokens + block_size - 1) // block_size)
    num_layers = 1
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    hidden_dim = kv_lora_rank + qk_rope_head_dim
    chunk_size = 128
    allocator = PinMemoryAllocator(64 * 1024 * 1024)
    kv_cache_src = generate_mla_kv_cache(
        num_blocks=num_blocks,
        device="npu",
        num_layers=num_layers,
        num_kv_heads=1,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        block_size=block_size,
        dtype=torch.bfloat16,
    )
    kv_cache_dst = generate_mla_kv_cache(
        num_blocks=num_blocks,
        device="npu",
        num_layers=num_layers,
        num_kv_heads=1,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        block_size=block_size,
        dtype=torch.bfloat16,
    )
    connector = VLLMPagedMemLayerwiseNPUConnector(
        hidden_dim,
        num_layers,
        use_gpu=True,
        chunk_size=chunk_size,
        dtype=torch.bfloat16,
        device="npu",
        use_mla=True,
    )
    connector_dst = VLLMPagedMemLayerwiseNPUConnector(
        hidden_dim,
        num_layers,
        use_gpu=True,
        chunk_size=chunk_size,
        dtype=torch.bfloat16,
        device="npu",
        use_mla=True,
    )
    starts = list(range(0, num_tokens, chunk_size))
    ends = [min(start + chunk_size, num_tokens) for start in starts]
    memory_objs = [
        allocator.allocate(
            connector.get_shape(end - start),
            torch.bfloat16,
            fmt=MemoryFormat.KV_MLA_FMT,
        )
        for start, end in zip(starts, ends, strict=True)
    ]
    assert all(memory_obj is not None for memory_obj in memory_objs)
    slot_mapping = torch.arange(num_tokens, dtype=torch.int32, device="npu")

    store_generator = connector.batched_from_gpu(
        [memory_objs],
        starts,
        ends,
        kvcaches=kv_cache_src,
        slot_mapping=slot_mapping,
        sync=True,
    )
    for _ in range(num_layers + 1):
        next(store_generator)
    load_consumer = connector_dst.batched_to_gpu(
        starts,
        ends,
        kvcaches=kv_cache_dst,
        slot_mapping=slot_mapping,
        sync=True,
    )
    next(load_consumer)
    load_consumer.send(memory_objs)
    next(load_consumer)
    torch.npu.synchronize()
    connector_dst._reap_completed_load_transfers()

    check_paged_kv_cache_equal(
        kv_cache_src,
        kv_cache_dst,
        slot_mapping,
        num_heads=1,
        head_size=kv_lora_rank,
        kv_format=3,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
    )
    for memory_obj in memory_objs:
        memory_obj.ref_count_down()
    assert allocator.memcheck()
    assert connector.gpu_buffer_allocator is not None
    assert connector.gpu_buffer_allocator.memcheck()
    assert connector_dst.gpu_buffer_allocator is not None
    assert connector_dst.gpu_buffer_allocator.memcheck()
    allocator.close()


@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_layerwise_mla_transfer_with_slot_holes(monkeypatch, slot_dtype):
    """Random cross-block slots and vLLM's -1 padding must be bit-exact."""
    monkeypatch.setattr(
        "lmcache.v1.gpu_connector.gpu_connectors."
        "permute_kv_caches_to_contiguous",
        ascend_permute_kv_caches_to_contiguous,
    )
    num_tokens = 513
    num_slots = 640
    block_size = 16
    num_blocks = num_slots // block_size
    hidden_dim = 512 + 64
    chunk_size = 127
    allocator = PinMemoryAllocator(64 * 1024 * 1024)
    kv_cache_src = generate_mla_kv_cache(
        num_blocks=num_blocks,
        device="npu",
        num_layers=1,
        num_kv_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_size=block_size,
        dtype=torch.bfloat16,
    )
    kv_cache_dst = generate_mla_kv_cache(
        num_blocks=num_blocks,
        device="npu",
        num_layers=1,
        num_kv_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_size=block_size,
        dtype=torch.bfloat16,
    )
    for key_cache, rope_cache in kv_cache_dst:
        key_cache.zero_()
        rope_cache.zero_()

    generator = torch.Generator(device="cpu").manual_seed(20260802)
    slot_mapping_cpu = torch.randperm(num_slots, generator=generator)[:num_tokens]
    slot_mapping_cpu[::7] = -1
    slot_mapping = slot_mapping_cpu.to(device="npu", dtype=slot_dtype)
    valid_slots = slot_mapping_cpu[slot_mapping_cpu >= 0].to(
        device="npu", dtype=torch.long
    )
    untouched_slots = torch.ones(num_slots, dtype=torch.bool)
    untouched_slots[slot_mapping_cpu[slot_mapping_cpu >= 0]] = False
    untouched_slots = torch.arange(num_slots)[untouched_slots].to(device="npu")

    connector = VLLMPagedMemLayerwiseNPUConnector(
        hidden_dim,
        1,
        use_gpu=True,
        chunk_size=chunk_size,
        dtype=torch.bfloat16,
        device="npu",
        use_mla=True,
    )
    connector_dst = VLLMPagedMemLayerwiseNPUConnector(
        hidden_dim,
        1,
        use_gpu=True,
        chunk_size=chunk_size,
        dtype=torch.bfloat16,
        device="npu",
        use_mla=True,
    )
    starts = list(range(0, num_tokens, chunk_size))
    ends = [min(start + chunk_size, num_tokens) for start in starts]
    memory_objs = [
        allocator.allocate(
            connector.get_shape(end - start),
            torch.bfloat16,
            fmt=MemoryFormat.KV_MLA_FMT,
        )
        for start, end in zip(starts, ends, strict=True)
    ]
    assert all(memory_obj is not None for memory_obj in memory_objs)

    store_generator = connector.batched_from_gpu(
        [memory_objs],
        starts,
        ends,
        kvcaches=kv_cache_src,
        slot_mapping=slot_mapping,
        sync=True,
    )
    for _ in range(2):
        next(store_generator)
    load_consumer = connector_dst.batched_to_gpu(
        starts,
        ends,
        kvcaches=kv_cache_dst,
        slot_mapping=slot_mapping,
        sync=True,
    )
    next(load_consumer)
    load_consumer.send(memory_objs)
    next(load_consumer)
    torch.npu.synchronize()
    connector_dst._reap_completed_load_transfers()

    src_key = kv_cache_src[0][0].reshape(num_slots, 512)
    src_rope = kv_cache_src[0][1].reshape(num_slots, 64)
    dst_key = kv_cache_dst[0][0].reshape(num_slots, 512)
    dst_rope = kv_cache_dst[0][1].reshape(num_slots, 64)
    assert torch.equal(src_key[valid_slots], dst_key[valid_slots])
    assert torch.equal(src_rope[valid_slots], dst_rope[valid_slots])
    assert torch.count_nonzero(dst_key[untouched_slots]) == 0
    assert torch.count_nonzero(dst_rope[untouched_slots]) == 0

    for memory_obj in memory_objs:
        memory_obj.ref_count_down()
    assert allocator.memcheck()
    assert connector.gpu_buffer_allocator is not None
    assert connector.gpu_buffer_allocator.memcheck()
    assert connector_dst.gpu_buffer_allocator is not None
    assert connector_dst.gpu_buffer_allocator.memcheck()
    allocator.close()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("defer_completion", [False, True])
def test_layerwise_mla_store_matches_bulk_store(
    monkeypatch, dtype, slot_dtype, defer_completion
):
    """Layerwise MLA D2H must match the known bulk MLA layout exactly."""
    # LMCache-Ascend applies this runtime patch when imported by vLLM. Apply
    # it explicitly here because this connector-only test has no vLLM process.
    monkeypatch.setattr(
        "lmcache.v1.gpu_connector.gpu_connectors."
        "permute_kv_caches_to_contiguous",
        ascend_permute_kv_caches_to_contiguous,
    )
    num_blocks = 64
    block_size = 16
    num_layers = 2
    num_kv_heads = 1
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    hidden_dim = kv_lora_rank + qk_rope_head_dim
    num_tokens = 300
    chunk_size = 128
    device = "npu"

    allocator = PinMemoryAllocator(64 * 1024 * 1024)
    kv_cache_src = generate_mla_kv_cache(
        num_blocks=num_blocks,
        device=device,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        block_size=block_size,
        dtype=dtype,
    )
    slot_mapping = torch.tensor(
        random.sample(range(num_blocks * block_size), num_tokens),
        device=device,
        dtype=slot_dtype,
    )
    starts = list(range(0, num_tokens, chunk_size))
    ends = [min(start + chunk_size, num_tokens) for start in starts]

    bulk_connector = VLLMPagedMemNPUConnectorV2(
        hidden_dim,
        num_layers,
        use_gpu=True,
        chunk_size=chunk_size,
        dtype=dtype,
        device=device,
        use_mla=True,
    )
    layerwise_connector = VLLMPagedMemLayerwiseNPUConnector(
        hidden_dim,
        num_layers,
        use_gpu=True,
        chunk_size=chunk_size,
        dtype=dtype,
        device=device,
        use_mla=True,
    )

    bulk_memory_objs = []
    for start, end in zip(starts, ends, strict=False):
        memory_obj = allocator.allocate(
            torch.Size([1, num_layers, end - start, hidden_dim]),
            dtype,
            fmt=MemoryFormat.KV_MLA_FMT,
        )
        assert memory_obj is not None
        bulk_connector.from_gpu(
            memory_obj,
            start,
            end,
            kvcaches=kv_cache_src,
            slot_mapping=slot_mapping,
            offset=0,
        )
        bulk_memory_objs.append(memory_obj)

    layerwise_memory_objs = [
        [
            allocator.allocate(
                torch.Size([end - start, hidden_dim]),
                dtype,
                fmt=MemoryFormat.KV_MLA_FMT,
            )
            for start, end in zip(starts, ends, strict=False)
        ]
        for _ in range(num_layers)
    ]
    assert all(
        memory_obj is not None
        for layer_memory_objs in layerwise_memory_objs
        for memory_obj in layer_memory_objs
    )

    store_generator = layerwise_connector.batched_from_gpu(
        layerwise_memory_objs,
        starts,
        ends,
        kvcaches=kv_cache_src,
        slot_mapping=slot_mapping,
        sync=True,
        defer_completion=defer_completion,
    )
    completion_event = None
    for _ in range(num_layers):
        completion_event = next(store_generator)
    final_value = next(store_generator)
    if defer_completion:
        assert completion_event is not None
        completion_event.synchronize()
        assert final_value is not None
        final_value.ref_count_down()
        store_generator.close()
    else:
        assert final_value is None
    torch.npu.synchronize()

    for layer_id in range(num_layers):
        for chunk_id, (start, end, bulk_obj, layerwise_obj) in enumerate(
            zip(
                starts,
                ends,
                bulk_memory_objs,
                layerwise_memory_objs[layer_id],
                strict=True,
            )
        ):
            assert bulk_obj.tensor is not None
            assert layerwise_obj.tensor is not None
            chunk_tokens = end - start
            bulk_flat = bulk_obj.tensor.view(-1)
            bulk_key_elements = (
                num_layers * chunk_tokens * kv_lora_rank
            )
            bulk_keys = bulk_flat[:bulk_key_elements].view(
                num_layers, chunk_tokens, kv_lora_rank
            )
            bulk_rope = bulk_flat[bulk_key_elements:].view(
                num_layers, chunk_tokens, qk_rope_head_dim
            )

            layerwise_flat = layerwise_obj.tensor.view(-1)
            layerwise_key_elements = chunk_tokens * kv_lora_rank
            layerwise_keys = layerwise_flat[:layerwise_key_elements].view(
                chunk_tokens, kv_lora_rank
            )
            layerwise_rope = layerwise_flat[layerwise_key_elements:].view(
                chunk_tokens, qk_rope_head_dim
            )

            torch.testing.assert_close(
                layerwise_keys,
                bulk_keys[layer_id],
                rtol=0,
                atol=0,
                msg=lambda msg: (
                    f"MLA key store mismatch at layer={layer_id}, "
                    f"chunk={chunk_id}: {msg}"
                ),
            )
            torch.testing.assert_close(
                layerwise_rope,
                bulk_rope[layer_id],
                rtol=0,
                atol=0,
                msg=lambda msg: (
                    f"MLA RoPE store mismatch at layer={layer_id}, "
                    f"chunk={chunk_id}: {msg}"
                ),
            )

    for memory_obj in bulk_memory_objs:
        memory_obj.ref_count_down()
    for layer_memory_objs in layerwise_memory_objs:
        for memory_obj in layer_memory_objs:
            memory_obj.ref_count_down()
    assert allocator.memcheck()
    allocator.close()


def test_vllm_paged_connector_v2_to_npu_bench(benchmark):
    target_patch = "lmcache_tests.v1.test_gpu_connector.VLLMPagedMemGPUConnectorV2"

    with patch(target_patch, new=VLLMPagedMemNPUConnectorV2):
        original_test_vllm_paged_connector_v2_to_gpu_bench(benchmark)


@pytest.mark.parametrize("use_gpu", [True])
@pytest.mark.parametrize("use_mla", [True, False])
def test_sglang_layerwise_connector_with_npu(use_gpu, use_mla):
    """
    Test SGLang NPU integration with LMCache-Ascend.

    This test verifies the complete workflow of SGLang NPU with LMCache-Ascend:
    1. Generate SGLang NPU Layer-Concatenated format KV cache
    2. Test KV cache transfer from NPU to CPU (store)
    3. Test KV cache transfer from CPU to NPU (load)
    4. Verify the data integrity after round-trip transfer

    KV cache format: [2, layer_nums, num_blocks, block_size, num_heads, head_dim]
    """
    num_blocks = 100
    block_size = 16
    num_layers = 32
    num_heads = 8
    head_size = 128
    device = "npu"
    dtype = torch.bfloat16
    hidden_dim = num_heads * head_size

    num_tokens = num_blocks * block_size // 2
    chunk_size = 256

    allocator = PinMemoryAllocator(1024 * 1024 * 1024)

    gpu_kv_src = generate_sglang_npu_kv_cache(
        num_layers=num_layers,
        num_blocks=num_blocks,
        block_size=block_size,
        num_heads=num_heads,
        head_size=head_size,
        device=device,
        dtype=dtype,
    )
    gpu_kv_dst = generate_sglang_npu_kv_cache(
        num_layers=num_layers,
        num_blocks=num_blocks,
        block_size=block_size,
        num_heads=num_heads,
        head_size=head_size,
        device=device,
        dtype=dtype,
    )

    slot_mapping = random.sample(range(0, num_blocks * block_size), num_tokens)
    slot_mapping = torch.tensor(slot_mapping, device=device, dtype=torch.int64)

    # Check the gpu_kv_kv is not the same before copying
    with pytest.raises(AssertionError):
        check_sglang_npu_kv_cache_equal(
            gpu_kv_src, gpu_kv_dst, slot_mapping, num_heads, head_size
        )

    connector = SGLangLayerwiseNPUConnector(
        hidden_dim,
        num_layers,
        use_gpu=use_gpu,
        chunk_size=chunk_size,
        dtype=dtype,
        device=device,
        use_mla=use_mla,
    )
    connector2 = SGLangLayerwiseNPUConnector(
        hidden_dim,
        num_layers,
        use_gpu=use_gpu,
        chunk_size=chunk_size,
        dtype=dtype,
        device=device,
        use_mla=use_mla,
    )
    assert connector.use_mla == use_mla
    assert connector2.use_mla == use_mla

    # from gpu to cpu
    starts = []
    ends = []
    memory_objs = []

    for start in range(0, num_tokens, chunk_size):
        end = min(start + chunk_size, num_tokens)
        shape_single_layer = connector.get_shape(end - start)
        memory_objs_multi_layer = []

        for layer_id in range(num_layers):
            mem_obj_single_layer = allocator.allocate(
                shape_single_layer, dtype, fmt=MemoryFormat.KV_T2D
            )
            memory_objs_multi_layer.append(mem_obj_single_layer)

        starts.append(start)
        ends.append(end)
        memory_objs.append(memory_objs_multi_layer)

    memory_objs = [list(row) for row in zip(*memory_objs, strict=False)]

    mem_obj_generator = connector.batched_from_gpu(
        memory_objs,
        starts,
        ends,
        kvcaches=gpu_kv_src,
        slot_mapping=slot_mapping,
        sync=True,
    )

    for layer_id in range(num_layers + 1):
        next(mem_obj_generator)

    # from cpu to gpu
    mem_obj_consumer = connector2.batched_to_gpu(
        starts,
        ends,
        kvcaches=gpu_kv_dst,
        slot_mapping=slot_mapping,
        sync=True,
    )

    next(mem_obj_consumer)
    for layer_id in range(num_layers):
        mem_obj_consumer.send(memory_objs[layer_id])

    # free all mem objs
    for mem_obj_multi_layer in memory_objs:
        for mem_obj in mem_obj_multi_layer:
            mem_obj.ref_count_down()

    assert allocator.memcheck()

    assert connector.gpu_buffer_allocator.memcheck()

    check_sglang_npu_kv_cache_equal(
        gpu_kv_src, gpu_kv_dst, slot_mapping, num_heads, head_size
    )

    allocator.close()
