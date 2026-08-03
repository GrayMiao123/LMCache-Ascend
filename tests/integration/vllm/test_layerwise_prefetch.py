# SPDX-License-Identifier: Apache-2.0
import threading
from unittest.mock import MagicMock

import pytest
import torch


def _adapter_module():
    pytest.importorskip("lmcache")
    pytest.importorskip("vllm")
    return pytest.importorskip("lmcache_ascend.integration.vllm.vllm_v1_adapter")


def test_mla_prefetch_window_event_and_advance_order():
    adapter_mod = _adapter_module()
    adapter = object.__new__(adapter_mod.LMCacheAscendConnectorV1Impl)
    adapter.current_layer = 0
    adapter.num_layers = 4
    adapter._mla_prefetch_depth = 2
    adapter._mla_prefetched_through = 1
    adapter._mla_prefetch_target = 1
    adapter._mla_prefetch_condition = threading.Condition()
    adapter._mla_prefetch_thread = None
    adapter._mla_prefetch_error = None
    adapter._mla_prefetch_results = None
    adapter._mla_prefetch_stop = False
    connector = MagicMock()
    adapter._mla_prefetch_connector = connector

    yielded = []
    producer_threads = []

    def retriever():
        yielded.append(2)
        producer_threads.append(threading.current_thread().name)
        yield None
        yielded.append(3)
        producer_threads.append(threading.current_thread().name)
        yield None
        yielded.append("complete")
        producer_threads.append(threading.current_thread().name)
        yield torch.tensor([True, True])

    adapter.layerwise_retrievers = [retriever()]
    adapter._start_mla_prefetch_producer(initial_target=1)
    producer_thread = adapter._mla_prefetch_thread
    assert producer_thread is not None

    adapter.wait_for_layer_load("layer.0")
    adapter.wait_for_layer_load("layer.1")
    adapter.wait_for_layer_load("layer.2")
    adapter.wait_for_layer_load("layer.3")
    producer_thread.join(timeout=1)
    assert not producer_thread.is_alive()
    adapter._stop_mla_prefetch_producer()

    assert yielded == [2, 3, "complete"]
    assert producer_threads == ["lmcache-mla-load-producer"] * 3
    waited_layers = [
        call.args[0]
        for call in connector.wait_for_mla_layer_load.call_args_list
    ]
    assert waited_layers == [0, 1, 2, 3]
    connector.end_mla_layerwise_prefetch.assert_called_once_with()
    connector.abort_mla_layerwise_prefetch.assert_not_called()
    assert adapter.current_layer == 4
    assert adapter._mla_prefetch_connector is None


def test_mla_prefetch_window_aborts_deferred_wait_state_on_failure():
    adapter_mod = _adapter_module()
    adapter = object.__new__(adapter_mod.LMCacheAscendConnectorV1Impl)
    adapter.current_layer = 0
    adapter.num_layers = 3
    adapter._mla_prefetch_depth = 2
    adapter._mla_prefetched_through = 0
    adapter._mla_prefetch_target = 0
    adapter._mla_prefetch_condition = threading.Condition()
    adapter._mla_prefetch_thread = None
    adapter._mla_prefetch_error = None
    adapter._mla_prefetch_results = None
    adapter._mla_prefetch_stop = False
    connector = MagicMock()
    adapter._mla_prefetch_connector = connector

    def failed_retriever():
        raise RuntimeError("injected retrieval failure")
        yield

    adapter.layerwise_retrievers = [failed_retriever()]
    adapter._start_mla_prefetch_producer(initial_target=1)

    with pytest.raises(RuntimeError, match="MLA load producer failed") as exc:
        adapter.current_layer = 1
        adapter.wait_for_layer_load("layer.1")

    assert isinstance(exc.value.__cause__, RuntimeError)
    assert str(exc.value.__cause__) == "injected retrieval failure"
    connector.abort_mla_layerwise_prefetch.assert_called_once_with()
    assert adapter._mla_prefetch_connector is None


def test_mla_prefetch_connector_waits_on_latest_layer_event(monkeypatch):
    pytest.importorskip("lmcache")
    connector_mod = pytest.importorskip(
        "lmcache_ascend.v1.npu_connector.npu_connectors"
    )
    connector = object.__new__(
        connector_mod.VLLMPagedMemLayerwiseNPUConnector
    )
    connector.use_mla = True
    connector.use_gpu = True
    connector._mla_layer_load_events = {}
    connector._mla_layer_load_events_lock = threading.Lock()
    connector._defer_mla_compute_wait = False

    stream = MagicMock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    first_event = MagicMock()
    last_event = MagicMock()

    assert connector.begin_mla_layerwise_prefetch()
    connector._record_mla_layer_load_event(0, first_event)
    connector._record_mla_layer_load_event(0, last_event)
    connector.wait_for_mla_layer_load(0)
    connector.end_mla_layerwise_prefetch()

    stream.wait_event.assert_called_once_with(last_event)
    assert not connector._defer_mla_compute_wait


def test_mla_prefetch_producer_binds_connector_device(monkeypatch):
    pytest.importorskip("lmcache")
    connector_mod = pytest.importorskip(
        "lmcache_ascend.v1.npu_connector.npu_connectors"
    )
    connector = object.__new__(
        connector_mod.VLLMPagedMemLayerwiseNPUConnector
    )
    connector.kvcaches_device = "npu:3"
    set_device = MagicMock()
    monkeypatch.setattr(torch.npu, "set_device", set_device)

    connector.prepare_mla_load_producer_thread()

    set_device.assert_called_once_with("npu:3")
