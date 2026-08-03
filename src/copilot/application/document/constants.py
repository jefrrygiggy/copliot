"""Shared constants for the document application layer.

This module exists to break the import cycle between
:mod:`copilot.application.document.service` and
:mod:`copilot.application.document.validation`:

* ``service`` imports the validators from ``validation``;
* ``validation`` needed ``ALLOWED_FILE_TYPES`` from ``service``.

By centralising the constant here, both modules import it from a dependency-free
location, and the public ``from copilot.application.document.service import
ALLOWED_FILE_TYPES`` re-export keeps the existing import surface stable.
"""

from __future__ import annotations

#: Supported upload file extensions. The magic-byte signature sniff and the
#: declared MIME whitelist (in :mod:`copilot.application.document.validation`)
#: refine this coarse allow-list per type.
ALLOWED_FILE_TYPES: frozenset[str] = frozenset(
    {"pdf", "docx", "txt", "md", "xlsx", "pptx"}
)

__all__ = ["ALLOWED_FILE_TYPES"]
