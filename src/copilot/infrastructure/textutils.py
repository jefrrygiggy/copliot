"""Shared text tokenization for lexical retrieval and evaluation metrics.

Extracted from the former ``llamaindex.bm25`` module so the evaluation
services and scripts keep their exact term-overlap behavior after the BM25
leg moved to Elasticsearch (which does its own analysis server-side).
"""

from __future__ import annotations

import re

# A token is kept iff it contains at least one ASCII letter/digit or CJK
# ideograph. Drops pure punctuation/whitespace tokens that jieba may emit.
_KEEP = re.compile(r"[A-Za-z0-9一-鿿]")


def tokenize_text(text: str) -> list[str]:
    """Segment text into lowercase terms: jieba words, punctuation dropped.

    ``jieba.lcut`` does Chinese (and mixed) word segmentation; the first call
    lazily loads the default dictionary (~1 s one-time cost, then fast).
    """
    if not text:
        return []
    import jieba  # imported lazily so module import never blocks on the dict

    return [t.lower() for t in jieba.lcut(text) if _KEEP.search(t)]
