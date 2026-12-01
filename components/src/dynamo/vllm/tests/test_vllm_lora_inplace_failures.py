# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Failure boundaries for in-place LoRA replacement."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("vllm.lora.request")

from dynamo.common.lora.manager import LoRAInfo  # noqa: E402
from dynamo.llm import lora_name_to_id  # noqa: E402
from dynamo.vllm.handlers import PrefillWorkerHandler  # noqa: E402
from dynamo.vllm.lora_state import LoRAState  # noqa: E402

pytestmark = [
    pytest.mark.unit,
    pytest.mark.core,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.asyncio,
]


@pytest.fixture
def handler(tmp_path):
    worker = PrefillWorkerHandler.__new__(PrefillWorkerHandler)
    worker.config = SimpleNamespace(
        engine_args=SimpleNamespace(max_loras=1, max_cpu_loras=1)
    )
    worker._lora_state = LoRAState()
    worker._lora_state.loaded_loras["adapterA"] = LoRAInfo(
        id=lora_name_to_id("adapterA"), path=str(tmp_path / "old")
    )
    worker._engine_loaded_loras = {"adapterA"}
    worker._lora_capacity_guard = asyncio.Lock()
    worker._pause_lock = asyncio.Lock()
    worker.engine_client = SimpleNamespace(
        add_lora=AsyncMock(),
        remove_lora=AsyncMock(),
        list_loras=AsyncMock(return_value={lora_name_to_id("adapterA")}),
        reset_prefix_cache=AsyncMock(),
    )
    worker._resolve_lora_source_path = AsyncMock(
        return_value=(True, str(tmp_path / "new"))
    )
    worker._unregister_lora_discovery = AsyncMock()
    return worker


@pytest.mark.parametrize("remove_fails", [False, True])
async def test_failed_swap_and_restore_forget_unverified_adapter(handler, remove_fails):
    old = handler._lora_state.loaded_loras["adapterA"]
    handler.engine_client.add_lora.side_effect = [
        RuntimeError("replacement activation failed"),
        RuntimeError("old checkpoint deleted"),
    ]
    if remove_fails:
        handler.engine_client.remove_lora.side_effect = RuntimeError(
            "engine unavailable"
        )

    result = await handler._swap_lora_in_place("adapterA", "file:///new", old)

    assert result["status"] == "error"
    handler.engine_client.remove_lora.assert_awaited_once_with(old.id)
    assert "adapterA" not in handler._lora_state.loaded_loras
    assert "adapterA" not in handler._engine_loaded_loras
    handler._unregister_lora_discovery.assert_awaited_once_with("adapterA")
    assert handler.engine_client.add_lora.await_count == 2
    replacement, restore = handler.engine_client.add_lora.await_args_list
    assert replacement.args[0].lora_path != old.path
    assert restore.args[0].lora_path == old.path
    assert restore.args[0].load_inplace is True


@pytest.mark.parametrize("failure", ["download_error", "exception", "cancelled"])
async def test_source_failure_leaves_no_stale_marker_or_engine_changes(
    handler, failure
):
    state = handler._lora_state
    old = state.loaded_loras["adapterA"]
    state.begin_request("adapterA")
    if failure == "download_error":
        handler._resolve_lora_source_path.return_value = (False, "download failed")
        result = await handler._swap_lora_in_place("adapterA", "file:///new", old)
        assert result["status"] == "error"
    else:
        error_type = RuntimeError if failure == "exception" else asyncio.CancelledError
        handler._resolve_lora_source_path.side_effect = error_type(
            "download interrupted"
        )
        with pytest.raises(error_type):
            await handler._swap_lora_in_place("adapterA", "file:///new", old)

    assert state.stale_path_drained == {}
    assert state.loaded_loras["adapterA"] == old
    handler.engine_client.add_lora.assert_not_awaited()
    handler.engine_client.remove_lora.assert_not_awaited()
    handler.engine_client.reset_prefix_cache.assert_not_awaited()
    handler._unregister_lora_discovery.assert_not_awaited()


async def test_failed_download_preserves_existing_stale_marker(handler):
    state = handler._lora_state
    state.begin_request("adapterA")
    state.mark_stale_path_requests("adapterA")
    previous_marker = state.stale_path_drained["adapterA"]
    handler._resolve_lora_source_path.return_value = (False, "download failed")

    result = await handler._swap_lora_in_place(
        "adapterA", "file:///new", state.loaded_loras["adapterA"]
    )

    assert result["status"] == "error"
    assert state.stale_path_drained == {"adapterA": previous_marker}
    assert state.has_stale_path_requests()
    handler.engine_client.add_lora.assert_not_awaited()


async def test_inplace_capacity_rechecked_after_concurrent_reservation(handler):
    state = handler._lora_state
    old = state.loaded_loras["adapterA"]
    state.begin_request("adapterA")
    downloading = asyncio.Event()
    resolved = asyncio.Event()

    async def resolve_source(_uri):
        downloading.set()
        await asyncio.wait_for(resolved.wait(), timeout=2)
        return True, "new-checkpoint"

    handler._resolve_lora_source_path.side_effect = resolve_source
    swap = asyncio.create_task(
        handler._swap_lora_in_place("adapterA", "file:///new", old)
    )
    try:
        await asyncio.wait_for(downloading.wait(), timeout=2)
        async with handler._lora_capacity_guard:
            state.loaded_loras["adapterB"] = LoRAInfo(id=-1, path="")
        resolved.set()
        result = await asyncio.wait_for(swap, timeout=2)
    finally:
        if not swap.done():
            swap.cancel()
            await asyncio.gather(swap, return_exceptions=True)

    assert result["status"] == "error"
    assert "--max-cpu-loras 1" in result["message"]
    assert state.loaded_loras["adapterA"] == old
    assert not state.has_stale_path_requests()
    handler.engine_client.add_lora.assert_not_awaited()
    handler.engine_client.remove_lora.assert_not_awaited()


async def test_successful_inplace_swap_marks_active_requests_and_preserves_cache(
    handler,
):
    state = handler._lora_state
    old = state.loaded_loras["adapterA"]
    state.begin_request("adapterA")
    drained = state.request_drained["adapterA"]

    result = await handler._swap_lora_in_place("adapterA", "file:///new", old)

    assert result["status"] == "success"
    assert state.loaded_loras["adapterA"].path != old.path
    assert state.stale_path_drained["adapterA"] is drained
    assert state.has_stale_path_requests()
    assert state.active_requests["adapterA"] == 1
    handler.engine_client.add_lora.assert_awaited_once()
    assert handler.engine_client.add_lora.await_args.args[0].load_inplace is True
    handler.engine_client.remove_lora.assert_not_awaited()
    handler.engine_client.reset_prefix_cache.assert_not_awaited()
    state.end_request("adapterA")
    assert not state.has_stale_path_requests()
