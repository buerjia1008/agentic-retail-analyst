import json
import unittest
from types import SimpleNamespace

from retail_agent.model_factory import (
    _clean_tool_arguments,
    _sanitize_tool_calls,
)


def _message(tool_calls):
    return SimpleNamespace(tool_calls=tool_calls)


def _tool_call(name, arguments):
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))


class GatewayToolArgumentTests(unittest.TestCase):
    def test_extra_bookkeeping_keys_are_stripped_for_zero_arg_tool(self):
        self.assertEqual(_clean_tool_arguments({"__valid__": "True"}, set()), {})

    def test_nested_arguments_object_is_unwrapped(self):
        cleaned = _clean_tool_arguments({"arguments": {"sql": "SELECT 1"}}, {"sql"})
        self.assertEqual(cleaned, {"sql": "SELECT 1"})

    def test_stringified_nested_arguments_are_unwrapped(self):
        cleaned = _clean_tool_arguments(
            json.dumps({"arguments": json.dumps({"query": "revenue"})}), {"query"}
        )
        self.assertEqual(cleaned, {"query": "revenue"})

    def test_alias_key_maps_to_declared_input(self):
        cleaned = _clean_tool_arguments({"query": "SELECT 1", "extra": 2}, {"sql"})
        self.assertEqual(cleaned, {"sql": "SELECT 1"})

    def test_sanitize_tool_calls_handles_all_calls(self):
        tools = [
            SimpleNamespace(name="inspect_retail_schema", inputs={}),
            SimpleNamespace(name="query_retail_data", inputs={"sql": {"type": "string"}}),
            SimpleNamespace(name="final_answer", inputs={"answer": {"type": "string"}}),
        ]
        calls = [
            _tool_call("inspect_retail_schema", {"__valid__": "True"}),
            _tool_call("query_retail_data", {"arguments": {"sql": "SELECT 1"}}),
            _tool_call("final_answer", {"answer": "42"}),
        ]
        _sanitize_tool_calls(_message(calls), tools)
        self.assertEqual(
            [call.function.arguments for call in calls],
            [{}, {"sql": "SELECT 1"}, {"answer": "42"}],
        )


if __name__ == "__main__":
    unittest.main()
