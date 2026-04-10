from __future__ import annotations

import re
import unicodedata
from collections import OrderedDict
from collections.abc import Iterable

from tender.models import AttributePair, CanonicalProductDocument, CatalogRecord


def normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).replace("Ё", "Е").replace("ё", "е")
    normalized = normalized.strip().lower()
    return re.sub(r"\s+", " ", normalized)


def parse_attribute_blob(blob: str) -> list[AttributePair]:
    attributes: list[AttributePair] = []
    for raw_part in blob.split(";"):
        part = raw_part.strip()
        if not part:
            continue
        if ":" not in part:
            attributes.append(AttributePair(key=part, value=""))
            continue
        key, value = part.split(":", 1)
        attributes.append(AttributePair(key=key.strip(), value=value.strip()))
    return attributes


def deduplicate_attributes(
    attribute_lists: Iterable[list[AttributePair]],
) -> list[AttributePair]:
    seen: OrderedDict[tuple[str, str], None] = OrderedDict()
    deduped: list[AttributePair] = []
    for attributes in attribute_lists:
        for attribute in attributes:
            fingerprint = (attribute.key, attribute.value)
            if fingerprint in seen:
                continue
            seen[fingerprint] = None
            deduped.append(attribute)
    return deduped


class RussianTextNormalizer:
    def build_document(self, record: CatalogRecord) -> CanonicalProductDocument:
        attrs = parse_attribute_blob(record.attrs_blob)
        attrs_text = "; ".join(attribute.combined for attribute in attrs if attribute.combined)
        semantic_fields = [
            record.name,
            record.category,
            attrs_text,
        ]
        semantic_text = " ".join(part.strip() for part in semantic_fields if part.strip())
        return CanonicalProductDocument(
            item_id=record.item_id,
            name=record.name.strip(),
            category=record.category.strip(),
            category_exact=normalize_text(record.category),
            attrs_text=attrs_text,
            semantic_text=semantic_text,
        )


def merge_catalog_records(records: list[CatalogRecord]) -> CatalogRecord:
    if not records:
        raise ValueError("Cannot merge an empty record list")
    first = records[0]
    deduped_attrs = deduplicate_attributes([parse_attribute_blob(record.attrs_blob) for record in records])
    merged_blob = ";".join(f"{attribute.key}:{attribute.value}".rstrip(":") for attribute in deduped_attrs)
    return CatalogRecord(
        item_id=first.item_id,
        name=first.name,
        category=first.category,
        attrs_blob=merged_blob,
    )
