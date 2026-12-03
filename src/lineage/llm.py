"""One LLM client for any endpoint compatible with the OpenAI API (OpenAI, Azure AI Foundry, Ollama, Groq, ...).

It counts the tokens used, to compare the models.
"""
import json
import os
import re

from openai import BadRequestError, OpenAI
from pydantic import BaseModel

from .config import env


def clean(content: str) -> str:
    """Removes the <think> blocks of reasoning models and the ``` fences around the output."""
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0]
    return content.strip()


class LLM:
    """prefix="LLM" for the models under evaluation, prefix="GT" for the model that creates the ground truth."""

    def __init__(self, model: str | None = None, prefix: str = "LLM"):
        self.model = model or env(f"{prefix}_MODEL")
        if not self.model:
            raise SystemExit(f"Set {prefix}_MODEL in the .env file")
        api_key = env(f"{prefix}_API_KEY") or os.getenv("OPENAI_API_KEY") or "not-needed"
        # max_retries: with several calls at a time (RAG evaluation) the quota of tokens per minute can be exceeded;
        # timeout: a request with no answer is retried after 2 minutes (the default is 10)
        self.client = OpenAI(base_url=env(f"{prefix}_BASE_URL"), api_key=api_key, max_retries=5, timeout=120)
        temperature = env(f"{prefix}_TEMPERATURE")
        self.temperature = float(temperature) if temperature is not None else None
        self.reasoning_effort = env(f"{prefix}_REASONING_EFFORT")
        self.tokens = 0  # tokens used so far, input + output

    def chat(self, messages: list[dict], **kwargs):
        """The whole message of the answer: its text, or the tools the model asks to call (kwargs: e.g. tools=...)."""
        params = {"model": self.model, "messages": messages, **kwargs}
        if self.temperature is not None:
            params["temperature"] = self.temperature
        if self.reasoning_effort:
            params["reasoning_effort"] = self.reasoning_effort
        response = self.client.chat.completions.create(**params)
        if response.usage:
            self.tokens += response.usage.total_tokens
        return response.choices[0].message

    def _create(self, messages: list[dict], **kwargs) -> str:
        return self.chat(messages, **kwargs).content or ""

    def text(self, messages: list[dict]) -> str:
        return clean(self._create(messages))

    def structured(self, messages: list[dict], schema: type[BaseModel]) -> BaseModel:
        """Answer constrained to a Pydantic schema (JSON schema). If the provider does not support it, JSON mode."""
        json_schema = schema.model_json_schema()
        try:
            content = self._create(messages, response_format={
                "type": "json_schema", "json_schema": {"name": schema.__name__, "schema": json_schema}})
        except BadRequestError:
            hint = {"role": "system", "content": "Reply only with JSON matching this schema:\n" + json.dumps(json_schema)}
            content = self._create([*messages, hint], response_format={"type": "json_object"})
        return schema.model_validate_json(clean(content))


def tokens_used(model) -> int:
    """Tokens used so far by an IE model (0 for the models that do not use an LLM)."""
    return model.llm.tokens if hasattr(model, "llm") else 0
