import os

from smolagents import Model, OpenAIModel, TransformersModel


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
        return OpenAIModel(
            model_id=model_id,
            api_base=api_base or os.environ.get("OPENAI_BASE_URL"),
            api_key=api_key,
        )
    raise ValueError(f"Unsupported model provider: {provider}")
