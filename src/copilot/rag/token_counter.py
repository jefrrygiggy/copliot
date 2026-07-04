"""Token counting utilities for cost tracking."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_encoder = None


def _get_encoder():
    global _encoder
    if _encoder is None:
        try:
            import tiktoken
            _encoder = tiktoken.get_encoding("cl100k_base")
        except ImportError:
            logger.warning("tiktoken not installed, using rough estimate")
            _encoder = False
    if _encoder is False:
        return None
    return _encoder


def count_tokens(text: str) -> int:
    """Count tokens using cl100k_base encoding."""
    enc = _get_encoder()
    if not enc:
        return len(text) // 4  # rough estimate
    return len(enc.encode(text))
