# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
# Standard
from unittest.mock import patch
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


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_layerwise_mla_store_matches_bulk_store(
    monkeypatch, dtype, slot_dtype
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
    )
    for _ in range(num_layers + 1):
        next(store_generator)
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
