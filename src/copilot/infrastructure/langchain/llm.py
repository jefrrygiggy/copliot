"""LLM factory — supports both Anthropic and OpenAI protocols.

For Tencent lkeap with Hunyuan models, the platform exposes Hunyuan via the
Anthropic protocol at ``/plan/anthropic``. We use ``ChatAnthropic`` with a
custom ``base_url`` and the model name ``hy3-preview`` (or whichever Hunyuan
variant you have access to).
"""

import os

from copilot.config import settings

_llm_cache: dict[tuple[float, bool], object] = {}


def get_chat_llm(temperature: float = 0, streaming: bool = False):
    """Lazy-init and cache the chat LLM based on ``settings.LLM_PROVIDER``."""
    key = (temperature, streaming)
    if key in _llm_cache:
        return _llm_cache[key]

    provider = (settings.LLM_PROVIDER or "anthropic").lower()

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        api_key = (
            settings.ANTHROPIC_API_KEY
            or settings.OPENAI_API_KEY  # fall back so users can reuse one var
            or os.environ.get("ANTHROPIC_API_KEY")
            or "not-configured"
        )
        _llm_cache[key] = ChatAnthropic(
            model=settings.ANTHROPIC_MODEL,
            temperature=temperature,
            streaming=streaming,
            api_key=api_key,
            base_url=settings.ANTHROPIC_BASE_URL or None,
            max_tokens=4096,
        )
    else:
        from langchain_openai import ChatOpenAI

        api_key = (
            settings.OPENAI_API_KEY
            or os.environ.get("OPENAI_API_KEY")
            or "not-configured"
        )
        kwargs = dict(
            model=settings.OPENAI_MODEL,
            temperature=temperature,
            streaming=streaming,
            api_key=api_key,
        )
        if settings.OPENAI_BASE_URL:
            kwargs["base_url"] = settings.OPENAI_BASE_URL
        _llm_cache[key] = ChatOpenAI(**kwargs)

    return _llm_cache[key]


def extract_text(response) -> str:
    """Extract plain text from an LLM response.

    Some providers (e.g. Anthropic reasoning models) return ``content`` as a
    list of typed blocks (``text``, ``thinking``). This helper pulls out just
    the readable text so callers always get a plain string.
    """
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text" and block.get("text"):
                    parts.append(block["text"])
            else:
                text = getattr(block, "text", None)
                if text:
                    parts.append(text)
        return "".join(parts)
    return str(content)
