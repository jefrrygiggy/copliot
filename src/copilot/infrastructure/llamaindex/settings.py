"""Configure LlamaIndex global Settings.

Call ``configure_llamaindex()`` once at startup (or lazily on first use) to
wire LlamaIndex to the same LLM and embedding model the rest of the project
uses, so there is no duplication of heavy models.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

_configured = False


def _patch_langchain_community_imports() -> None:
    """Patch langchain_community to handle missing chat model imports.

    llama-index-llms-langchain imports various chat models from
    langchain_community at module load time, but recent versions removed them.
    We monkey-patch the module's __getattr__ to return stubs for missing names.
    """
    import langchain_community.chat_models as chat_models_module

    # Models that LlamaIndex tries to import but may not exist
    _stub_names = {
        "ChatFireworks", "ChatOllama", "ChatTogether", "ChatVertexAI",
        "ChatMlflow", "ChatDatabricks", "ChatWatsonx",
    }

    _original_getattr = getattr(chat_models_module, "__getattr__", None)

    def _patched_getattr(name: str):
        if name in _stub_names:
            return type(name, (), {"__init__": lambda self, *a, **kw: None})
        if name == "ChatOpenAI":
            from langchain_openai import ChatOpenAI
            return ChatOpenAI
        if _original_getattr:
            return _original_getattr(name)
        raise AttributeError(f"module {chat_models_module.__name__!r} has no attribute {name!r}")

    chat_models_module.__getattr__ = _patched_getattr  # type: ignore[attr-defined]


def _patch_llamaindex_openai_utils() -> None:
    """Patch LlamaIndex OpenAI utils to handle non-OpenAI models gracefully.

    The LlamaIndex langchain adapter calls openai_modelname_to_contextsize()
    for ChatOpenAI instances, which fails for third-party models like DeepSeek.
    We patch it to return a default context window for unknown models.
    """
    try:
        from llama_index.llms.openai import utils as openai_utils

        _original_fn = openai_utils.openai_modelname_to_contextsize

        def _patched_modelname_to_contextsize(model_name: str) -> int:
            try:
                return _original_fn(model_name)
            except ValueError:
                # Return a reasonable default for unknown models
                return 128000

        openai_utils.openai_modelname_to_contextsize = _patched_modelname_to_contextsize
    except ImportError:
        pass


def configure_llamaindex() -> None:
    """Set LlamaIndex global settings to reuse existing LLM and embeddings."""
    global _configured
    if _configured:
        return

    # Ensure ChatOpenAI is available for LlamaIndex's langchain adapter
    _patch_langchain_community_imports()
    _patch_llamaindex_openai_utils()

    from llama_index.core import Settings

    # LLM — reuse the project's ChatAnthropic / ChatOpenAI via LangChain adapter
    from llama_index.llms.langchain import LangChainLLM
    from llama_index.core.base.llms.types import CompletionResponse, ChatResponse
    from langchain_core.messages import AIMessage

    from copilot.infrastructure.langchain.llm import get_chat_llm

    def _extract_lc_content(content) -> str:
        """Extract plain text from LangChain AIMessage.content.

        Handles both plain strings and mimo-v2.5 reasoning-model block lists.
        """
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        parts.append(block.get("text", ""))
                elif hasattr(block, "text"):
                    parts.append(block.text)
            return "".join(parts) if parts else str(content)
        return str(content)

    # Patch LangChainLLM.complete to handle reasoning models (mimo-v2.5)
    # that return content as a list of blocks instead of a plain string.
    _orig_complete = LangChainLLM.complete.__wrapped__  # unwrap decorator

    def _patched_complete(self, prompt, formatted=False, **kwargs):
        if not formatted:
            prompt = self.completion_to_prompt(prompt)
        output = self._llm.invoke(prompt, **kwargs)
        if isinstance(output, AIMessage):
            output = _extract_lc_content(output.content)
        return CompletionResponse(text=output)

    LangChainLLM.complete = _patched_complete

    # Same patch for chat method
    _orig_chat = LangChainLLM.chat.__wrapped__ if hasattr(LangChainLLM.chat, '__wrapped__') else None

    Settings.llm = LangChainLLM(llm=get_chat_llm(temperature=0, streaming=False))

    # Embeddings — reuse the project's BGE HuggingFace embeddings
    from llama_index.embeddings.langchain import LangchainEmbedding

    from copilot.infrastructure.langchain.embeddings import get_embedding_model

    Settings.embed_model = LangchainEmbedding(get_embedding_model())

    # Chunk defaults (used by node parsers if needed)
    Settings.chunk_size = 512
    Settings.chunk_overlap = 80

    _configured = True
