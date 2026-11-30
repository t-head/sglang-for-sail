"""Chat request abort must run on transport failure and task cancellation."""

import asyncio
import unittest
from unittest.mock import AsyncMock

from sglang.srt.entrypoints.openai.sse_utils import CleanupStreamingResponse
from starlette.requests import ClientDisconnect


class TestChatStreamCleanup(unittest.IsolatedAsyncioTestCase):
    async def make_response(self, send_error=None, generator_error=None):
        async def generate():
            yield b"data: first\n\n"
            if generator_error:
                raise generator_error
            yield b"data: second\n\n"

        async def send(message):
            if message["type"] == "http.response.body" and send_error:
                raise send_error

        cleanup = AsyncMock()
        response = CleanupStreamingResponse(generate(), background=cleanup)
        scope = {"type": "http", "asgi": {"spec_version": "2.4"}}
        return response, cleanup, scope, send

    async def test_normal_completion_runs_cleanup_once(self):
        response, cleanup, scope, send = await self.make_response()
        await response(scope, AsyncMock(), send)
        cleanup.assert_awaited_once()

    async def test_closed_transport_runs_cleanup_and_preserves_error(self):
        error = RuntimeError("TCPTransport closed=True; the handler is closed")
        response, cleanup, scope, send = await self.make_response(send_error=error)
        with self.assertRaises(RuntimeError) as caught:
            await response(scope, AsyncMock(), send)
        self.assertIs(caught.exception, error)
        cleanup.assert_awaited_once()

    async def test_oserror_disconnect_runs_cleanup(self):
        response, cleanup, scope, send = await self.make_response(send_error=OSError())
        with self.assertRaises(ClientDisconnect):
            await response(scope, AsyncMock(), send)
        cleanup.assert_awaited_once()

    async def test_generator_error_runs_cleanup(self):
        response, cleanup, scope, send = await self.make_response(
            generator_error=ValueError("parser failure")
        )
        with self.assertRaisesRegex(ValueError, "parser failure"):
            await response(scope, AsyncMock(), send)
        cleanup.assert_awaited_once()

    async def test_cancelled_task_runs_cleanup(self):
        entered = asyncio.Event()

        async def generate():
            entered.set()
            await asyncio.Event().wait()
            yield b"unreachable"

        cleanup = AsyncMock()
        response = CleanupStreamingResponse(generate(), background=cleanup)
        scope = {"type": "http", "asgi": {"spec_version": "2.4"}}
        task = asyncio.create_task(response(scope, AsyncMock(), AsyncMock()))
        await entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        cleanup.assert_awaited_once()

    async def test_cleanup_failure_is_not_retried(self):
        response, cleanup, scope, send = await self.make_response()
        cleanup.side_effect = ValueError("cleanup failure")
        with self.assertRaisesRegex(ValueError, "cleanup failure"):
            await response(scope, AsyncMock(), send)
        cleanup.assert_awaited_once()

    async def test_old_asgi_disconnect_runs_cleanup(self):
        response, cleanup, scope, send = await self.make_response()
        scope["asgi"]["spec_version"] = "2.3"
        await response(scope, AsyncMock(return_value={"type": "http.disconnect"}), send)
        cleanup.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
