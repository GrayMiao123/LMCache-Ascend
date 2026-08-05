# SPDX-License-Identifier: Apache-2.0
# Standard
import queue
import threading
from unittest.mock import MagicMock, call

# Third Party
from lmcache.v1.cache_engine import LMCacheEngine

# First Party
from lmcache_ascend.v1.cache_engine import (
    AscendLMCacheEngine,
    LayerwiseStoreWork,
    ThreadSafeEventList,
)


def test_non_mla_layerwise_store_uses_upstream_path(monkeypatch):
    engine = object.__new__(AscendLMCacheEngine)
    engine._mla_layerwise_store_enabled = False

    def upstream_store_layer(_self, _tokens, mask=None, **_kwargs):
        del mask
        yield "upstream"

    monkeypatch.setattr(LMCacheEngine, "store_layer", upstream_store_layer)

    assert list(engine.store_layer([1, 2, 3])) == ["upstream"]


def test_existing_store_async_queue_payload_remains_supported():
    engine = object.__new__(AscendLMCacheEngine)
    engine._async_store_enabled = True
    engine._device_id = None
    engine._store_queue = queue.Queue()
    engine._store_lock = threading.Lock()
    engine._store_cv = threading.Condition(engine._store_lock)
    engine._pending_store_reqs = {"req-bulk": 1}
    engine._run_store_pipeline = MagicMock()
    kwargs = {"slot_mapping": "mapping"}
    engine._store_queue.put(
        ("req-bulk", [1, 2], None, None, None, 2, kwargs)
    )
    engine._store_queue.put(None)

    engine._store_worker_loop()

    engine._run_store_pipeline.assert_called_once_with(
        "req-bulk", [1, 2], None, None, None, 2, kwargs
    )
    assert engine._pending_store_reqs == {}


def test_complete_layerwise_store_waits_before_publish_and_releases_staging():
    engine = object.__new__(AscendLMCacheEngine)
    engine._engine_state_lock = threading.RLock()
    engine.storage_manager = MagicMock()
    engine.store_location = "LocalCPUBackend"
    engine.kv_events = ThreadSafeEventList()
    engine.stats_monitor = MagicMock()

    operation_order = []
    completion_event = MagicMock()
    completion_event.synchronize.side_effect = lambda: operation_order.append("wait")
    engine.storage_manager.batched_put.side_effect = (
        lambda *_args, **_kwargs: operation_order.append("put")
    )
    staging_obj = MagicMock()
    layer0_objs = [MagicMock()]
    layer1_objs = [MagicMock()]
    cache_event = MagicMock()

    work = LayerwiseStoreWork(
        req_id="req-1",
        completion_event=completion_event,
        keys=[["layer-0"], ["layer-1"]],
        memory_objs=[layer0_objs, layer1_objs],
        cache_events=[cache_event],
        monitor_req_id="monitor-1",
        num_stored_tokens=256,
        total_tokens=256,
        total_kv_size=1024,
        started_at=0.0,
        staging_obj=staging_obj,
    )

    engine._complete_layerwise_store(work)

    assert operation_order == ["wait", "put", "put"]
    assert engine.storage_manager.batched_put.call_args_list == [
        call(["layer-0"], layer0_objs, location="LocalCPUBackend"),
        call(["layer-1"], layer1_objs, location="LocalCPUBackend"),
    ]
    assert engine.kv_events.drain() == [cache_event]
    engine.stats_monitor.on_store_finished.assert_called_once_with(
        "monitor-1", 256
    )
    staging_obj.ref_count_down.assert_called_once_with()


def test_complete_layerwise_store_releases_unpublished_layers_on_failure():
    engine = object.__new__(AscendLMCacheEngine)
    engine._engine_state_lock = threading.RLock()
    engine.storage_manager = MagicMock()
    engine.storage_manager.batched_put.side_effect = [None, RuntimeError("put failed")]
    engine.store_location = "LocalCPUBackend"
    engine.kv_events = ThreadSafeEventList()
    engine.stats_monitor = MagicMock()

    first_layer_obj = MagicMock()
    failed_layer_obj = MagicMock()
    staging_obj = MagicMock()
    work = LayerwiseStoreWork(
        req_id="req-1",
        completion_event=MagicMock(),
        keys=[["layer-0"], ["layer-1"]],
        memory_objs=[[first_layer_obj], [failed_layer_obj]],
        cache_events=[],
        monitor_req_id="monitor-1",
        num_stored_tokens=256,
        total_tokens=256,
        total_kv_size=1024,
        started_at=0.0,
        staging_obj=staging_obj,
    )

    try:
        engine._complete_layerwise_store(work)
    except RuntimeError as error:
        assert str(error) == "put failed"
    else:
        raise AssertionError("Expected the mocked batched_put failure")

    first_layer_obj.ref_count_down.assert_not_called()
    failed_layer_obj.ref_count_down.assert_called_once_with()
    staging_obj.ref_count_down.assert_called_once_with()
