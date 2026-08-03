"""Compatibility exports for the domain-owned document event contract.

New application and domain code imports :mod:`copilot.domain.document.events`.
This module remains as a stable infrastructure import path for workers and
external integrations created before the contract was moved.
"""

from copilot.domain.document.events import (
    EVENT_TYPE_EMBED,
    EVENT_TYPE_GAP_REEVALUATE,
    EVENT_TYPE_INDEX,
    EVENT_TYPE_PARSE,
    DocumentEvent,
    embed_event,
    gap_reevaluation_event,
    index_event,
    parse_event,
)

__all__ = [
    "EVENT_TYPE_PARSE",
    "EVENT_TYPE_EMBED",
    "EVENT_TYPE_GAP_REEVALUATE",
    "EVENT_TYPE_INDEX",
    "DocumentEvent",
    "parse_event",
    "embed_event",
    "gap_reevaluation_event",
    "index_event",
]
