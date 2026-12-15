"""Round-trip the custom template wire format across arbitrary stream splits."""

import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(1.0, "base-a-test-cpu")


class TestXingchenDetector(CustomTestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="record",
                    parameters={
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "count": {"type": "integer"},
                            "data": {"type": "object"},
                            "enabled": {"type": "boolean"},
                        },
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="now", parameters={"type": "object", "properties": {}}
                ),
            ),
        ]

    def parser(self):
        return FunctionCallParser(self.tools, "xingchen")

    @staticmethod
    def wire(name, args):
        values = "".join(
            f"<param_key>{k}</param_key><param_value>"
            + (v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
            + "</param_value>"
            for k, v in args.items()
        )
        return f"<tool_call>{name}{values}</tool_call>"

    def assert_stream(self, chunks, expected):
        parser = self.parser()
        merged = {}
        normal = ""
        for chunk in chunks:
            text, calls = parser.parse_stream_chunk(chunk)
            normal += text
            for call in calls:
                entry = merged.setdefault(call.tool_index, {"name": None, "args": ""})
                if call.name:
                    entry["name"] = call.name
                entry["args"] += call.parameters or ""
        self.assertEqual(normal, "prefix")
        self.assertEqual(
            [(v["name"], json.loads(v["args"])) for v in merged.values()], expected
        )

    def test_template_values_and_all_stream_boundaries(self):
        for value in (
            "00123",
            "true",
            '"quoted"',
            "\n中文 <b>内容</b>\n",
            "before </tool_call> after",
        ):
            args = {
                "text": value,
                "count": 2,
                "data": {"items": [None, 3, "汉字"]},
                "enabled": False,
            }
            text = "prefix" + self.wire("record", args) + self.wire("now", {})
            expected = [("record", args), ("now", {})]
            normal, calls = self.parser().parse_non_stream(text)
            self.assertEqual(normal, "prefix")
            self.assertEqual(
                [(c.name, json.loads(c.parameters)) for c in calls], expected
            )
            for split in range(len(text) + 1):
                with self.subTest(value=value, split=split):
                    self.assert_stream([text[:split], text[split:]], expected)
            self.assert_stream(list(text), expected)

    def test_orphan_key_and_unknown_tool_recovery(self):
        text = (
            "prefix<tool_call>missing<param_key>x</param_key>"
            "<param_value>1</param_value></tool_call>"
            "<tool_call>record<param_key>orphan</param_key>"
            "<param_key>text</param_key><param_value>ok</param_value></tool_call>"
        )
        self.assert_stream(list(text), [("record", {"text": "ok"})])
        _, calls = self.parser().parse_non_stream(text)
        self.assertEqual(json.loads(calls[0].parameters), {"text": "ok"})

    def test_long_string_streams_before_closing_tag(self):
        parser = self.parser()
        _, header = parser.parse_stream_chunk(
            "prefix<tool_call>record<param_key>text</param_key><param_value>"
        )
        value = '\n中文 "quoted" \\ & <b>content</b>\n' * 1024
        _, middle = parser.parse_stream_chunk(value + "</param")
        self.assertIn("中文", "".join(c.parameters for c in middle))
        _, tail = parser.parse_stream_chunk(
            "_value><param_key>count</param_key>"
            "<param_value>2</param_value></tool_call>"
        )
        self.assertEqual(
            json.loads("".join(c.parameters for c in header + middle + tail)),
            {"text": value, "count": 2},
        )
        self.assertEqual(parser.parse_stream_end(), ("", []))

    def test_truncated_announced_call_is_reported(self):
        for tail in ("unfinished", "done</param_value>"):
            with self.subTest(tail=tail):
                parser = self.parser()
                parser.parse_stream_chunk(
                    "<tool_call>record<param_key>text</param_key><param_value>" + tail
                )
                self.assertEqual(parser.parse_stream_end(), ("", []))
                self.assertEqual(parser.detector.incomplete_tool_call_indices, {0})

    def test_finish_flushes_plain_text_suffix(self):
        parser = self.parser()
        start, _ = parser.parse_stream_chunk("2 <")
        end, calls = parser.parse_stream_end()
        self.assertEqual(start + end, "2 <")
        self.assertEqual(calls, [])

    def test_string_schema_forms_preserve_json_looking_values(self):
        for schema in (
            {"enum": ["true", "false"]},
            {"type": ["string"]},
            {"anyOf": [{"type": "string"}, {"type": "null"}]},
            {"allOf": [{"type": "string"}, {"minLength": 1}]},
        ):
            with self.subTest(schema=schema):
                self.tools[0].function.parameters["properties"]["text"] = schema
                content = "prefix" + self.wire("record", {"text": "true"})
                _, calls = self.parser().parse_non_stream(content)
                self.assertEqual(json.loads(calls[0].parameters), {"text": "true"})
                self.assert_stream(list(content), [("record", {"text": "true"})])

    def test_mixed_schema_preserves_number_and_null(self):
        self.tools[0].function.parameters["properties"]["text"] = {
            "type": ["string", "integer", "null"]
        }
        for value in (9, None, "true"):
            content = "prefix" + self.wire("record", {"text": value})
            self.assert_stream(list(content), [("record", {"text": value})])

    def test_no_tools_preserves_text(self):
        text = self.wire("now", {})
        self.assertEqual(
            FunctionCallParser([], "xingchen").parse_non_stream(text), (text, [])
        )


if __name__ == "__main__":
    unittest.main()
