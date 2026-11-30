"""Xingchen tool calls with adjacent param_key/param_value XML tags."""

import re

from sglang.srt.function_call.core_types import StructureInfo, _GetInfoFunc
from sglang.srt.function_call.poolside_v1_detector import PoolsideV1Detector


class XingchenDetector(PoolsideV1Detector):
    """Reuse the XML call state machine with Xingchen's template delimiters.

    String values are raw text, including leading/trailing newlines. Other
    values are JSON encoded. Tool schemas disambiguate JSON-looking strings.
    """

    arg_key_start = "<param_key>"
    arg_key_end = "</param_key>"
    arg_value_start = "<param_value>"
    arg_value_end = "</param_value>"
    stream_string_values = True
    tool_call_regex = re.compile(
        r"<tool_call>((?:<param_value>.*?</param_value>|"
        r"(?!<param_value>|</tool_call>).)*?)</tool_call>",
        re.DOTALL,
    )
    arg_pair_regex = re.compile(
        r"<param_key>([^<]*?)</param_key>\s*<param_value>(.*?)</param_value>",
        re.DOTALL,
    )
    _partial_tag_prefixes = (
        PoolsideV1Detector.tool_call_start_token,
        PoolsideV1Detector.tool_call_end_token,
        arg_key_start,
        arg_key_end,
        arg_value_start,
        arg_value_end,
    )

    @staticmethod
    def _normalize_arg_value(raw: str) -> str:
        return raw

    def structure_info(self) -> _GetInfoFunc:
        return lambda name: StructureInfo(
            begin=f"<tool_call>{name}",
            end="</tool_call>",
            trigger="<tool_call>",
        )
