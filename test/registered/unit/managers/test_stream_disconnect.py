"""Cancellation must work even when a parser buffers all generated text."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class TestStreamDisconnect(unittest.IsolatedAsyncioTestCase, CustomTestCase):
    def setup_request(self, *, stream=True, background=False):
        manager = object.__new__(TokenizerManager)
        manager.incremental_streaming_output = False
        manager.abort_request = Mock()
        state = SimpleNamespace(
            out_list=[],
            finished=False,
            event=asyncio.Event(),
            customized_info_reported_keys=set(),
            time_stats=SimpleNamespace(response_sent_to_client_time=1),
        )
        manager.rid_to_state = {"request": state}
        obj = SimpleNamespace(rid="request", stream=stream, background=background)
        request = SimpleNamespace(is_disconnected=AsyncMock(return_value=True))
        return manager, state, obj, request

    @staticmethod
    def enqueue(state):
        state.out_list.append({"text": "unfinished tool argument", "meta_info": {}})
        state.event.set()

    async def test_active_stream_aborts_without_waiting_for_an_sse_chunk(self):
        manager, state, obj, request = self.setup_request()
        self.enqueue(state)
        gen = manager._wait_one_response(obj, request)
        with self.assertRaisesRegex(ValueError, "disconnected"):
            await anext(gen)
        manager.abort_request.assert_called_once_with("request")

    async def test_non_stream_disconnect_still_aborts(self):
        manager, state, obj, request = self.setup_request(stream=False)
        self.enqueue(state)
        with self.assertRaisesRegex(ValueError, "disconnected"):
            await anext(manager._wait_one_response(obj, request))
        manager.abort_request.assert_called_once_with("request")

    async def test_background_stream_keeps_running(self):
        manager, state, obj, request = self.setup_request(background=True)
        self.enqueue(state)
        gen = manager._wait_one_response(obj, request)
        self.assertEqual((await anext(gen))["text"], "unfinished tool argument")
        request.is_disconnected.assert_not_called()
        manager.abort_request.assert_not_called()
        await gen.aclose()

    async def test_background_batch_children_keep_running(self):
        manager, state, _, request = self.setup_request()
        batch = GenerateReqInput(
            text=["first", "second"], rid=["request", "second"],
            stream=True, background=True,
        )
        batch.normalize_batch_and_arguments()
        child = batch[0]
        self.assertTrue(child.background)
        self.enqueue(state)
        gen = manager._wait_one_response(child, request)
        self.assertEqual((await anext(gen))["text"], "unfinished tool argument")
        request.is_disconnected.assert_not_called()
        await gen.aclose()

    async def test_live_stream_checks_at_most_once_per_second(self):
        manager, state, obj, request = self.setup_request()
        request.is_disconnected.return_value = False
        with patch("sglang.srt.managers.tokenizer_manager.time") as clock:
            clock.monotonic.return_value = 10.0
            gen = manager._wait_one_response(obj, request)
            for _ in range(3):
                self.enqueue(state)
                await anext(gen)
            request.is_disconnected.assert_awaited_once()
            request.is_disconnected.return_value = True
            clock.monotonic.return_value = 11.1
            self.enqueue(state)
            with self.assertRaisesRegex(ValueError, "disconnected"):
                await anext(gen)
        manager.abort_request.assert_called_once_with("request")


if __name__ == "__main__":
    unittest.main()
