# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager


@contextmanager
def mstx_range(name: str):
    """Emit an optional MSTX range when torch_npu provides the API."""
    torch_npu = None
    range_id = None
    try:
        import torch_npu

        range_id = torch_npu.npu.mstx.range_start(name)
    except (ImportError, AttributeError, RuntimeError):
        pass

    try:
        yield
    finally:
        if torch_npu is not None and range_id is not None:
            torch_npu.npu.mstx.range_end(range_id)
