"""SSE chunk building utilities for OpenAI chat completions streaming."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import List, Optional, Union

import anyio
import msgspec
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send


class CleanupStreamingResponse(StreamingResponse):
    """Run request cleanup even when sending a stream fails."""

    def __init__(
        self, *args, close_stream: Callable[[], Awaitable[None]] | None = None, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self._close_stream = close_stream

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Starlette runs background tasks only after a successful stream. A
        # closed transport can raise before that point, skipping request abort.
        background, self.background = self.background, None
        try:
            await super().__call__(scope, receive, send)
        finally:

            async def cleanup():
                close_iterator = getattr(self.body_iterator, "aclose", None)
                try:
                    if close_iterator is not None:
                        await close_iterator()
                finally:
                    if self._close_stream is not None:
                        await self._close_stream()
                    if background is not None:
                        await background()

            # The child owns cleanup even when a direct Task.cancel() arrives
            # after the first disconnect or while Starlette unwinds its scope.
            with anyio.CancelScope(shield=True):
                task = asyncio.create_task(cleanup())
                cancelled = False
                while not task.done():
                    try:
                        await asyncio.shield(task)
                    except asyncio.CancelledError:
                        cancelled = True
                task.result()
                if cancelled:
                    raise asyncio.CancelledError


_SSE_DATA_B = b"data: "
_SSE_NL_B = b"\n\n"


class StreamDelta(msgspec.Struct, omit_defaults=True):
    """Delta content for streaming responses.

    OpenAI Python SDK's ChoiceDelta does not declare reasoning_content; it is
    surfaced via pydantic `extra`. With omit_defaults=True, defaulting to
    None would drop the key entirely from the SSE payload, making
    `data.reasoning_content` raise AttributeError on the client. Keep it
    required (no default) so it is always serialized as null or a string.
    """

    reasoning_content: Optional[str]
    role: Optional[str] = None
    content: Optional[str] = None


class StreamChoice(msgspec.Struct):
    """A single choice in a streaming response."""

    index: int
    delta: StreamDelta
    logprobs: Optional[dict] = None
    finish_reason: Optional[str] = None
    matched_stop: Union[None, int, str] = None


class StreamChunk(msgspec.Struct, omit_defaults=True):
    """A complete streaming chunk."""

    id: str
    object: str
    created: int
    model: str
    choices: List[StreamChoice]
    usage: Optional[dict] = None


_stream_encoder = msgspec.json.Encoder()


def build_sse_content(
    chunk_id: str,
    created: int,
    model: str,
    index: int,
    role: Optional[str] = None,
    content: Optional[str] = None,
    reasoning_content: Optional[str] = None,
    finish_reason: Optional[str] = None,
    logprobs: Optional[dict] = None,
    matched_stop: Union[None, int, str] = None,
    usage: Optional[dict] = None,
) -> str:
    """Build an SSE chunk string for content/reasoning updates.

    Args:
        chunk_id: Request ID for this chunk
        created: Unix timestamp
        model: Model name
        index: Choice index
        role: Message role (usually "assistant")
        content: Text content delta
        reasoning_content: Reasoning/thinking content delta
        finish_reason: Finish reason if done
        logprobs: Log probabilities if requested
        matched_stop: Stop token/string that was matched
        usage: Token usage statistics

    Returns:
        SSE-formatted string "data: {...}\\n\\n"
    """
    delta = StreamDelta(role=role, content=content, reasoning_content=reasoning_content)
    choice = StreamChoice(
        index=index,
        delta=delta,
        logprobs=logprobs,
        finish_reason=finish_reason,
        matched_stop=matched_stop,
    )
    chunk = StreamChunk(
        id=chunk_id,
        object="chat.completion.chunk",
        created=created,
        model=model,
        choices=[choice],
        usage=usage,
    )
    return (_SSE_DATA_B + _stream_encoder.encode(chunk) + _SSE_NL_B).decode()
