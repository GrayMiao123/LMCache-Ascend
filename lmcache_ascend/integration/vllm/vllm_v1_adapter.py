# SPDX-License-Identifier: Apache-2.0
# Standard
import os
import threading
from typing import TYPE_CHECKING, Any, Optional

# Third Party
from lmcache.integration.vllm.vllm_v1_adapter import (
    LMCacheConnectorMetadata,
    LMCacheConnectorV1Impl,
)
from lmcache.logging import init_logger
from lmcache.utils import _lmcache_nvtx_annotate
from vllm.config import (
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorRole,
)
from vllm.distributed.parallel_state import get_pp_group
from vllm.v1.request import RequestStatus
import torch

if TYPE_CHECKING:
    # Third Party
    from vllm.forward_context import ForwardContext
    from vllm.v1.request import Request

logger = init_logger(__name__)


class LMCacheAscendConnectorV1Impl(LMCacheConnectorV1Impl):
    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        parent: KVConnectorBase_V1,
    ):
        logger.debug("Initializing LMCacheAscendConnectorV1Impl")
        super().__init__(vllm_config, role, parent)
        self.store_async = self.config.store_async
        self._wait_for_save_done = True
        self._finished_req_ids_waiting_for_save: set[str] = set()
        self._late_finished_sending: set[str] = set()
        self._mla_prefetch_connector: Optional[Any] = None
        self._mla_prefetched_through = -1
        self._mla_prefetch_target = -1
        self._mla_prefetch_condition = threading.Condition()
        self._mla_prefetch_thread: Optional[threading.Thread] = None
        self._mla_prefetch_error: Optional[Exception] = None
        self._mla_prefetch_results: Optional[list[torch.Tensor]] = None
        self._mla_prefetch_stop = False
        self._mla_prefetch_depth = max(
            1,
            int(os.getenv("LMCACHE_ASCEND_MLA_PREFETCH_DEPTH", "2")),
        )
        logger.debug("store_async: %s", self.store_async)

    @_lmcache_nvtx_annotate
    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        self.current_layer = 0
        self._wait_for_save_done = False
        self._stop_mla_prefetch_producer()
        if self._mla_prefetch_connector is not None:
            # A preempted/failed forward may not reach its final layer hook.
            # Release its deferred-wait bookkeeping before replacing the
            # upstream retriever list; generator finalizers own data cleanup.
            self._mla_prefetch_connector.abort_mla_layerwise_prefetch()
        self._mla_prefetch_connector = None
        self._mla_prefetched_through = -1
        self._mla_prefetch_target = -1
        self._mla_prefetch_error = None
        self._mla_prefetch_results = None
        self._mla_prefetch_stop = False

        gpu_connector = None
        if self.lmcache_engine is not None:
            gpu_connector = getattr(self.lmcache_engine, "gpu_connector", None)
        begin_prefetch = getattr(
            gpu_connector,
            "begin_mla_layerwise_prefetch",
            None,
        )
        prefetch_enabled = (
            self.use_layerwise
            and not self.enable_blending
            and forward_context.attn_metadata is not None
            and self._mla_prefetch_depth > 1
            and callable(begin_prefetch)
            and begin_prefetch()
        )

        try:
            super().start_load_kv(forward_context, **kwargs)
            self._mark_failed_p2p_loads_for_recompute()

            if not prefetch_enabled or not self.layerwise_retrievers:
                if prefetch_enabled:
                    gpu_connector.end_mla_layerwise_prefetch()
                return

            self._mla_prefetch_connector = gpu_connector
            # The upstream adapter has already submitted layer 0.  A dedicated
            # producer advances the remaining retrievers so storage lookup and
            # H2D/scatter submission never run on the model execution thread.
            self._mla_prefetched_through = 0
            initial_last = min(
                self.num_layers - 1,
                self._mla_prefetch_depth - 1,
            )
            self._start_mla_prefetch_producer(initial_last)
        except Exception:
            self._stop_mla_prefetch_producer()
            if prefetch_enabled:
                # Do not leave the connector in deferred-wait mode if setup or
                # an early storage retrieval fails.
                gpu_connector.abort_mla_layerwise_prefetch()
            self._mla_prefetch_connector = None
            raise

    def _start_mla_prefetch_producer(self, initial_target: int) -> None:
        with self._mla_prefetch_condition:
            self._mla_prefetch_target = initial_target
        self._mla_prefetch_thread = threading.Thread(
            target=self._run_mla_prefetch_producer,
            name="lmcache-mla-load-producer",
            daemon=True,
        )
        self._mla_prefetch_thread.start()
        logger.debug(
            "Started MLA background load producer with depth %d",
            self._mla_prefetch_depth,
        )

    def _run_mla_prefetch_producer(self) -> None:
        try:
            connector = self._mla_prefetch_connector
            assert connector is not None
            prepare_thread = getattr(
                connector,
                "prepare_mla_load_producer_thread",
                None,
            )
            if callable(prepare_thread):
                prepare_thread()

            while True:
                with self._mla_prefetch_condition:
                    self._mla_prefetch_condition.wait_for(
                        lambda: self._mla_prefetch_stop
                        or self._mla_prefetched_through
                        < self._mla_prefetch_target
                    )
                    if self._mla_prefetch_stop:
                        return
                    next_layer = self._mla_prefetched_through + 1

                for layerwise_retriever in self.layerwise_retrievers:
                    ret_token_mask = next(layerwise_retriever)
                    if ret_token_mask is not None:
                        raise RuntimeError(
                            "MLA retriever completed before layer "
                            f"{next_layer} was submitted"
                        )

                with self._mla_prefetch_condition:
                    self._mla_prefetched_through = next_layer
                    self._mla_prefetch_condition.notify_all()

                if next_layer == self.num_layers - 1:
                    results = []
                    for layerwise_retriever in self.layerwise_retrievers:
                        ret_token_mask = next(layerwise_retriever)
                        assert ret_token_mask is not None
                        results.append(ret_token_mask)
                    with self._mla_prefetch_condition:
                        self._mla_prefetch_results = results
                        self._mla_prefetch_condition.notify_all()
                    return
        except Exception as error:
            with self._mla_prefetch_condition:
                self._mla_prefetch_error = error
                self._mla_prefetch_condition.notify_all()

    def _request_mla_prefetch(self, target_layer: int) -> None:
        with self._mla_prefetch_condition:
            self._raise_mla_prefetch_error_locked()
            self._mla_prefetch_target = max(
                self._mla_prefetch_target,
                target_layer,
            )
            self._mla_prefetch_condition.notify_all()

    def _wait_for_mla_layer_submission(self, layer_id: int) -> None:
        with self._mla_prefetch_condition:
            self._mla_prefetch_condition.wait_for(
                lambda: self._mla_prefetched_through >= layer_id
                or self._mla_prefetch_error is not None
            )
            self._raise_mla_prefetch_error_locked()

    def _wait_for_mla_prefetch_results(self) -> list[torch.Tensor]:
        with self._mla_prefetch_condition:
            self._mla_prefetch_condition.wait_for(
                lambda: self._mla_prefetch_results is not None
                or self._mla_prefetch_error is not None
            )
            self._raise_mla_prefetch_error_locked()
            assert self._mla_prefetch_results is not None
            return self._mla_prefetch_results

    def _raise_mla_prefetch_error_locked(self) -> None:
        if self._mla_prefetch_error is not None:
            raise RuntimeError("MLA load producer failed") from (
                self._mla_prefetch_error
            )

    def _stop_mla_prefetch_producer(self) -> None:
        thread = self._mla_prefetch_thread
        if thread is None:
            return
        with self._mla_prefetch_condition:
            self._mla_prefetch_stop = True
            self._mla_prefetch_condition.notify_all()
        thread.join()
        self._mla_prefetch_thread = None

    @_lmcache_nvtx_annotate
    def wait_for_layer_load(self, layer_name: str) -> None:
        if self._mla_prefetch_connector is None:
            super().wait_for_layer_load(layer_name)
            return

        layer_id = self.current_layer
        logger.debug("Waiting for prefetched MLA layer %d", layer_id)
        connector = self._mla_prefetch_connector
        try:
            self._wait_for_mla_layer_submission(layer_id)
            connector.wait_for_mla_layer_load(layer_id)

            # Sliding the bounded window is only a condition-variable signal.
            # The model thread does not perform storage lookup or NPU submission.
            target_layer = min(
                self.num_layers - 1,
                layer_id + self._mla_prefetch_depth,
            )
            self._request_mla_prefetch(target_layer)

            if layer_id == self.num_layers - 1:
                for ret_token_mask in self._wait_for_mla_prefetch_results():
                    num_retrieved_tokens = ret_token_mask.sum().item()
                    logger.info("Retrieved %d tokens", num_retrieved_tokens)
                self._stop_mla_prefetch_producer()
                connector.end_mla_layerwise_prefetch()
                self._mla_prefetch_connector = None

            self.current_layer += 1
        except Exception:
            self._stop_mla_prefetch_producer()
            connector.abort_mla_layerwise_prefetch()
            self._mla_prefetch_connector = None
            raise

    def _mark_failed_p2p_loads_for_recompute(self) -> None:
        gpu_connector = getattr(self.lmcache_engine, "gpu_connector", None)
        drain = getattr(gpu_connector, "drain_failed_load_req_ids", None)
        if drain is None:
            return
        failed_req_ids = drain()
        if not failed_req_ids:
            return

        metadata = self._parent._get_connector_metadata()
        if not isinstance(metadata, LMCacheConnectorMetadata):
            return

        for request in metadata.requests:
            if request.req_id not in failed_req_ids:
                continue
            load_spec = request.load_spec
            if load_spec is None or not load_spec.can_load:
                continue

            tokens = request.token_ids
            slot_mapping = request.slot_mapping
            token_mask = torch.ones(len(tokens), dtype=torch.bool)
            masked_token_count = (
                load_spec.vllm_cached_tokens
                // self._lmcache_chunk_size
                * self._lmcache_chunk_size
            )
            token_mask[:masked_token_count] = False

            lmcache_cached_tokens = load_spec.lmcache_cached_tokens
            expected_mask = token_mask[:lmcache_cached_tokens]
            ret_mask = torch.zeros(lmcache_cached_tokens, dtype=torch.bool)

            missing_blocks = self.record_failed_blocks(
                request.req_id,
                expected_mask,
                ret_mask,
                slot_mapping[:lmcache_cached_tokens],
            )
            self._invalid_block_ids.update(missing_blocks)
            logger.error(
                "Marked %d KV blocks invalid for req %s after P2P pull "
                "failure; vLLM will recompute them locally.",
                len(missing_blocks),
                request.req_id,
            )

    @_lmcache_nvtx_annotate
    def wait_for_save(self):
        """Blocking until the KV cache is saved to the connector buffer."""

        connector_metadata = self._parent._get_connector_metadata()
        assert isinstance(connector_metadata, LMCacheConnectorMetadata)

        if self.kv_role == "kv_consumer":
            if self.lmcache_engine is not None:
                for request in connector_metadata.requests:
                    self.lmcache_engine.lookup_unpin(request.req_id)
            self._wait_for_save_done = True
            return

        # lmcache-ascend start: skip save on passive ranks ---------------------
        # Under save_only_first_rank (default for MLA/DSA), only the first rank
        # owns a storage_manager; the other ranks are "passive" and neither
        # store nor look up locally. The base store() already no-ops for them,
        # and _local_persist_skip's local lookup would assert on the missing
        # storage_manager. Short-circuit the whole save path for these ranks.
        if self.lmcache_engine is not None and self.lmcache_engine._is_passive():
            for request in connector_metadata.requests:
                self.lmcache_engine.lookup_unpin(request.req_id)
            self._wait_for_save_done = True
            self._replay_finished_stores_after_save()
            return
        # lmcache-ascend end --------------------------------------------------

        if self.use_layerwise:
            assert not self.store_async, (
                "Layerwise storing is not supported with async store"
            )
            for request in connector_metadata.requests:
                layerwise_storer = self._layerwise_save_storers.pop(
                    request.req_id, None
                )
                if layerwise_storer is not None:
                    next(layerwise_storer)
                self.lmcache_engine.lookup_unpin(request.req_id)
            self._wait_for_save_done = True
            self._replay_finished_stores_after_save()
            return

        assert len(self.kv_caches) > 0
        kvcaches = list(self.kv_caches.values())

        assert self.lmcache_engine is not None

        # lmcache-ascend start ---------------------
        ordering_event = torch.npu.Event()
        ordering_event.record()
        # lmcache-ascend end ---------------------

        for request in connector_metadata.requests:
            self.lmcache_engine.lookup_unpin(request.req_id)

            try:
                save_spec = request.save_spec
                token_ids = request.token_ids

                # lmcache-ascend start: local-vs-remote hit distinction ------
                # ``save_spec.skip_leading_tokens`` is seeded from the *total*
                # LMCache hit (local + remote). When the matched prefix was
                # pulled from a remote peer, the local CPU backend is still
                # cold for those chunks, so skipping them here makes every
                # subsequent request re-pull the same KV from the peer.
                # Re-derive how many leading tokens are *already local* and, if
                # a remote-loaded prefix is missing locally, persist it into the
                # local backend so later hits stay local.
                persist_remote_skip = self._local_persist_skip(request, token_ids)
                # lmcache-ascend end ----------------------------------------

                if (
                    (save_spec is None or not save_spec.can_save)
                    and self.kv_role != "kv_producer"
                    and persist_remote_skip is None
                ):
                    continue

                slot_mapping = request.slot_mapping
                assert isinstance(slot_mapping, torch.Tensor)
                assert len(slot_mapping) == len(token_ids)

                # lmcache-ascend start ---------------------
                slot_mapping = slot_mapping.pin_memory()
                with torch.npu.stream(self.lmcache_engine.gpu_connector.store_stream):
                    slot_mapping_npu = slot_mapping.to(
                        device="npu", dtype=torch.long, non_blocking=True
                    )
                # lmcache-ascend end ---------------------

                if persist_remote_skip is not None:
                    skip_leading_tokens = persist_remote_skip
                elif save_spec is not None:
                    skip_leading_tokens = save_spec.skip_leading_tokens
                else:
                    skip_leading_tokens = 0

                if skip_leading_tokens == len(token_ids):
                    continue
                skip_leading_tokens = (
                    skip_leading_tokens
                    // self._lmcache_chunk_size
                    * self._lmcache_chunk_size
                )

                store_mask = torch.ones(len(token_ids), dtype=torch.bool)
                store_mask[:skip_leading_tokens] = False

                logger.info(
                    "Storing KV cache for %d out of %d tokens "
                    "(skip_leading_tokens=%d) for request %s",
                    len(token_ids) - skip_leading_tokens,
                    len(token_ids),
                    skip_leading_tokens,
                    request.req_id,
                )

                is_last_prefill = request.is_last_prefill
                if is_last_prefill:
                    if request.disagg_spec:
                        request.disagg_spec.is_last_prefill = True
                else:
                    if not self.enable_blending:
                        token_len = len(token_ids)
                        aligned_token_len = (
                            token_len
                            // self._lmcache_chunk_size
                            * self._lmcache_chunk_size
                        )
                        token_ids = token_ids[:aligned_token_len]
                        store_mask = store_mask[:aligned_token_len]
                        slot_mapping = slot_mapping[:aligned_token_len]

                self.lmcache_engine.store(
                    token_ids,
                    mask=store_mask,
                    kvcaches=kvcaches,
                    slot_mapping=slot_mapping,
                    offset=skip_leading_tokens,
                    transfer_spec=request.disagg_spec,
                    request_configs=request.request_configs,
                    req_id=request.req_id,
                    ordering_event=ordering_event,
                    slot_mapping_npu=slot_mapping_npu,
                )

                if get_pp_group().is_last_rank:
                    save_spec.skip_leading_tokens = len(token_ids)
                    if request.disagg_spec:
                        request.disagg_spec.num_transferred_tokens = len(token_ids)
            except Exception:
                # Do not let one failing request abort the save loop
                logger.exception(
                    "wait_for_save failed for request %s; skipping save",
                    request.req_id,
                )
                continue

        self._wait_for_save_done = True
        self._replay_finished_stores_after_save()

    def _local_persist_skip(self, request, token_ids) -> Optional[int]:
        """Decide whether a remote-loaded prefix must be persisted locally.

        The base save path skips every token LMCache reported as a hit
        (``save_spec.skip_leading_tokens`` == total local + remote hit). For a
        prefix pulled from a remote peer, the local CPU backend is still cold,
        so skipping it forces a re-pull on every subsequent request.

        Returns the chunk-aligned number of leading tokens to skip when the
        request must back-fill the local cache (i.e. some matched-and-loaded
        prefix is not yet local), or ``None`` to keep the base save behavior
        unchanged.
        """
        if self.kv_role == "kv_consumer":
            return None
        # Only meaningful when a local CPU backend exists to back-fill into.
        if not getattr(self.config, "local_cpu", False):
            return None
        save_spec = request.save_spec
        if save_spec is None:
            return None
        load_spec = getattr(request, "load_spec", None)
        if load_spec is None or not load_spec.can_load:
            return None
        loaded_prefix = load_spec.lmcache_cached_tokens
        if loaded_prefix <= 0:
            return None

        # Contiguous prefix already resident in the local CPU backend.
        local_present = self.lmcache_engine.lookup(
            token_ids,
            search_range=["LocalCPUBackend"],
            pin=False,
            request_configs=request.request_configs,
        )
        local_present = (
            local_present // self._lmcache_chunk_size * self._lmcache_chunk_size
        )
        if local_present >= loaded_prefix:
            # Whole matched prefix is already local; nothing to back-fill.
            return None

        logger.info(
            "Persisting remote-loaded KV into local cache for request %s: "
            "local_prefix=%d loaded_prefix=%d (storing %d trailing tokens)",
            request.req_id,
            local_present,
            loaded_prefix,
            len(token_ids) - local_present,
        )
        return local_present

    def _may_register_store_after_wait_for_save(self, request: "Request") -> bool:
        if self.kv_role == "kv_consumer":
            return False
        save_spec = request.save_spec
        if save_spec is None:
            return False
        if not save_spec.can_save and self.kv_role != "kv_producer":
            return False
        return save_spec.skip_leading_tokens != len(request.token_ids)

    def _replay_finished_stores_after_save(self) -> None:
        if not self._finished_req_ids_waiting_for_save or self.lmcache_engine is None:
            return

        finished_sending = self.lmcache_engine.get_finished_stores(
            self._finished_req_ids_waiting_for_save
        )
        if finished_sending:
            self._late_finished_sending |= finished_sending
        self._finished_req_ids_waiting_for_save = set()

    @_lmcache_nvtx_annotate
    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[Optional[set[str]], Optional[set[str]]]:
        if self.lmcache_engine is None:
            return None, None
        query_req_ids = set(finished_req_ids)
        if not self._wait_for_save_done:
            # NOTE (gingfung): The is a workaround logic for the case
            # where the requests is deferred (i.e. spec_decode or MTP)
            # and the model_runner call get_finished before wait_for_save.
            connector_metadata = self._parent._get_connector_metadata()
            assert isinstance(connector_metadata, LMCacheConnectorMetadata)

            waiting_for_save = {
                request.req_id
                for request in connector_metadata.requests
                if request.req_id in finished_req_ids
                and self._may_register_store_after_wait_for_save(request)
            }
            if waiting_for_save:
                self._finished_req_ids_waiting_for_save |= waiting_for_save
                query_req_ids -= waiting_for_save

        finished_sending = self.lmcache_engine.get_finished_stores(query_req_ids)
        if self._late_finished_sending:
            finished_sending |= self._late_finished_sending
            self._late_finished_sending = set()
        return (
            finished_sending if finished_sending else None,
            None,
        )

    def handle_preemptions(self, preempted_req_ids: set[str]) -> None:
        if self.lmcache_engine is None:
            return

        logger.debug(
            "LMCache-Ascend handling preemptions: req_ids=%s",
            sorted(preempted_req_ids),
        )

        # Lookup pins are request-scoped and normally released in wait_for_save().
        # A preempted request may leave that path before its metadata is replayed.
        for req_id in preempted_req_ids:
            self.lmcache_engine.lookup_unpin(req_id)

        if not self.store_async or self.kv_role == "kv_consumer":
            return

        waited_req_ids = self.lmcache_engine.wait_for_pending_stores(preempted_req_ids)
        if waited_req_ids:
            logger.info(
                "Handled preemptions after draining async stores: req_ids=%s",
                sorted(waited_req_ids),
            )

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        _, return_params = super().request_finished(request, block_ids)

        # chunk_hashes return start ---------------------
        if getattr(self.config, "enable_chunk_hashes_return", False):
            inner = self.lookup_client
            while hasattr(inner, "actual_lookup_client"):
                inner = inner.actual_lookup_client
            new_hashes = inner.get_cached_hashes(request.request_id)
            return_params = return_params or {}
            return_params["chunk_hashes"] = new_hashes
        # chunk_hashes return end ---------------------

        if (
            request.status == RequestStatus.FINISHED_ABORTED
            and self.lmcache_engine is not None
        ):
            self.lmcache_engine.lookup_unpin(request.request_id)

            if self.store_async and self.kv_role != "kv_consumer":
                try:
                    self.lmcache_engine.wait_for_pending_stores({request.request_id})
                except Exception:
                    logger.warning(
                        "wait_for_pending_stores failed for aborted request %s",
                        request.request_id,
                        exc_info=True,
                    )

        delay_free = self.store_async and self.kv_role != "kv_consumer"
        return delay_free, return_params
