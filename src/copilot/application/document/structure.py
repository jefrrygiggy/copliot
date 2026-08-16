"""Canonical structure produced by every supported document parser.

The ingestion pipeline deliberately separates *partitioning* from *chunking*.
Parsers recover ordered semantic elements first; the chunker then combines
whole elements under heading and token constraints.  Stable element locators
also let evaluation ground evidence without depending on volatile chunk IDs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ElementType = Literal[
    "title",
    "heading",
    "paragraph",
    "list_item",
    "table",
    "caption",
    "code",
    "quote",
]


@dataclass(frozen=True, slots=True)
class DocumentElement:
    """One ordered, semantically atomic element from a source document."""

    element_id: str
    element_type: ElementType
    text: str
    order: int
    heading_path: tuple[str, ...] = ()
    heading_level: int | None = None
    page_number: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    parent_id: str | None = None
    caption: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class StructuredDocument:
    """Format-independent document tree in source reading order."""

    file_type: str
    elements: tuple[DocumentElement, ...]
    parser: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_text(self) -> str:
        """Return a deterministic, human-readable representation.

        This compatibility view keeps the old ``extract_text`` API available;
        chunking consumes ``elements`` directly and never has to reconstruct
        structure from this serialized form.
        """

        blocks: list[str] = []
        for element in self.elements:
            text = element.text.strip()
            if not text:
                continue
            if element.element_type in {"title", "heading"}:
                level = min(6, max(1, element.heading_level or 1))
                blocks.append(f"{'#' * level} {text}")
            elif element.element_type == "list_item":
                blocks.append(text if text.lstrip().startswith(("- ", "* ")) else f"- {text}")
            elif element.element_type == "table":
                blocks.append(text if text.startswith("[表格]") else f"[表格]\n{text}")
            elif element.element_type == "code":
                blocks.append(text if text.startswith("[代码块") else f"[代码块]\n{text}")
            else:
                blocks.append(text)
        return "\n\n".join(blocks).strip()


class DocumentTreeBuilder:
    """Small stateful helper that assigns heading paths and stable locators."""

    def __init__(self, file_type: str, parser: str) -> None:
        self.file_type = file_type
        self.parser = parser
        self._elements: list[DocumentElement] = []
        self._headings: list[str] = []

    def add(
        self,
        element_type: ElementType,
        text: str,
        *,
        heading_level: int | None = None,
        page_number: int | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        parent_id: str | None = None,
        caption: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        value = text.strip()
        if not value:
            return
        if element_type in {"title", "heading"}:
            level = min(6, max(1, heading_level or 1))
            self._headings = self._headings[: level - 1]
            self._headings.append(value)
            heading_level = level
        order = len(self._elements)
        self._elements.append(
            DocumentElement(
                element_id=f"e{order:06d}",
                element_type=element_type,
                text=value,
                order=order,
                heading_path=tuple(self._headings),
                heading_level=heading_level,
                page_number=page_number,
                bbox=bbox,
                parent_id=parent_id,
                caption=caption,
                metadata=metadata or {},
            )
        )

    def build(self, *, metadata: dict[str, Any] | None = None) -> StructuredDocument:
        return StructuredDocument(
            file_type=self.file_type,
            elements=tuple(self._elements),
            parser=self.parser,
            metadata=metadata or {},
        )
