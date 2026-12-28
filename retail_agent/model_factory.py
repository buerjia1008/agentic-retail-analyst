"""Model factories for the retail agent.

`openai-compatible` uses a tolerant `SanitizingOpenAIModel`: some hosted or
gateway-served models (for example reasoning models behind a Bifrost gateway)
emit tool calls with extra bookkeeping keys such as `__valid__` or wrap the
arguments in another `{"arguments": {...}}` object. smolagents validates tool
arguments strictly, so this wrapper unwraps and filters them to the tool's
declared input schema before the agent executes the call.
"""
import json
import os

from smolagents import Model, OpenAIModel, TransformersModel


FALLBACK_TOOL_ARGS = {
    "query_retail_data": {"sql"},
    "search_retail_definitions": {"query"},
    "final_answer": {"answer"},
}


def _clean_tool_arguments(arguments, allowed_keys):
    """Unwrap nested argument objects and keep only declared tool inputs."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (TypeError, ValueError):
            arguments = {}
    allowed = set(allowed_keys or [])
    if isinstance(arguments, dict):
        for wrapper in ("arguments", "args", "parameters", "kwargs"):
            if wrapper in arguments and wrapper not in allowed:
                inner = arguments[wrapper]
                if isinstance(inner, str):
                    try:
                        inner = json.loads(inner)
                    except (TypeError, ValueError):
                        pass
                if isinstance(inner, dict):
                    arguments = inner
                    break
    if not isinstance(arguments, dict):
        arguments = {}
    if not allowed:
        return {}
    cleaned = {key: value for key, value in arguments.items() if key in allowed}
    if not any(key in cleaned for key in allowed) and len(allowed) == 1:
        target = next(iter(allowed))
        for alias in ("sql", "query", "statement", "sql_query", "question", "answer", "text", "content", "input"):
            if alias in arguments:
                cleaned = {target: arguments[alias]}
                break
        else:
            for value in arguments.values():
                if isinstance(value, str):
                    cleaned = {target: value}
                    break
    return cleaned


def _sanitize_tool_calls(message, tools):
    """Filter each tool call's arguments to the tool's input schema in place."""
    allowed_map = {
        tool.name: set((tool.inputs or {}).keys())
        for tool in (tools or [])
    }
    for tool_call in getattr(message, "tool_calls", None) or []:
        name = getattr(tool_call.function, "name", None)
        allowed = allowed_map.get(name)
        if allowed is None:
            allowed = FALLBACK_TOOL_ARGS.get(name)
        if allowed is not None:
            tool_call.function.arguments = _clean_tool_arguments(
                tool_call.function.arguments, allowed
            )
    return message


class SanitizingOpenAIModel(OpenAIModel):
    """OpenAIModel that tolerates extra/nested tool-call arguments from gateways."""

    def generate(
        self,
        messages,
        stop_sequences=None,
        response_format=None,
        tools_to_call_from=None,
        **kwargs,
    ):
        message = super().generate(
            messages,
            stop_sequences=stop_sequences,
            response_format=response_format,
            tools_to_call_from=tools_to_call_from,
            **kwargs,
        )
        return _sanitize_tool_calls(message, tools_to_call_from)


def build_model(
    provider: str,
    model_id: str,
    revision: str = "main",
    api_base: str | None = None,
) -> Model:
    if provider == "transformers":
        return TransformersModel(
            model_id=model_id,
            model_kwargs={"revision": revision},
            max_new_tokens=1200,
            do_sample=False,
        )
    if provider == "openai-compatible":
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key or not api_key.strip():
            raise ValueError(
                "OPENAI_API_KEY is required for the openai-compatible provider."
            )
        extra = {}
        if os.environ.get("OPENAI_MAX_TOKENS"):
            extra["max_tokens"] = int(os.environ["OPENAI_MAX_TOKENS"])
        if os.environ.get("OPENAI_TEMPERATURE"):
            extra["temperature"] = float(os.environ["OPENAI_TEMPERATURE"])
        return SanitizingOpenAIModel(
            model_id=model_id,
            api_base=api_base or os.environ.get("OPENAI_BASE_URL"),
            api_key=api_key,
            **extra,
        )
    raise ValueError(f"Unsupported model provider: {provider}")
