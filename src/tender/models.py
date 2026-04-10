from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class CatalogRecord:
    item_id: str
    name: str
    category: str
    attrs_blob: str


@dataclass(slots=True)
class AttributePair:
    key: str
    value: str

    @property
    def combined(self) -> str:
        return f"{self.key} {self.value}".strip()


@dataclass(slots=True)
class CanonicalProductDocument:
    item_id: str
    name: str
    category: str
    category_exact: str
    attrs_text: str
    semantic_text: str


@dataclass(slots=True)
class SearchResult:
    item_id: str
    fused_score: float
    payload: dict[str, object] = field(default_factory=dict)
