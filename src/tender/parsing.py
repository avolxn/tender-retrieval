from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

from tender.models import CatalogRecord
from tender.text import merge_catalog_records


def iter_catalog_records(path: Path) -> Iterator[CatalogRecord]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter=";", quotechar='"')
        for row in reader:
            if len(row) != 4:
                continue
            yield CatalogRecord(
                item_id=row[0].strip(),
                name=row[1].strip(),
                category=row[2].strip(),
                attrs_blob=row[3].strip(),
            )


def iter_deduplicated_catalog_records(path: Path) -> Iterator[CatalogRecord]:
    yield from load_deduplicated_catalog_records(path)


def load_deduplicated_catalog_records(path: Path) -> list[CatalogRecord]:
    grouped: dict[str, list[CatalogRecord]] = defaultdict(list)
    for record in iter_catalog_records(path):
        grouped[record.item_id].append(record)
    return [merge_catalog_records(records) for records in grouped.values()]
