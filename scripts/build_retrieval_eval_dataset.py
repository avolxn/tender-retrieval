#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tender.text import normalize_text


@dataclass(slots=True)
class QueryAggregate:
    raw_query: str
    total_contracts: int = 0
    doc_counts: dict[str, int] = field(default_factory=dict)

    def add(self, *, cte_id: str) -> None:
        self.total_contracts += 1
        self.doc_counts[cte_id] = self.doc_counts.get(cte_id, 0) + 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build retrieval evaluation dataset from contracts and catalog")
    parser.add_argument("--contracts-path", default="data/contracts.csv")
    parser.add_argument("--catalog-path", default="data/catalog_items.csv")
    parser.add_argument("--output-dir", default="data/retrieval_eval")
    parser.add_argument(
        "--min-dominant-share",
        type=float,
        default=0.7,
        help="Minimum share of the dominant cte_id for a query to be kept in the final dataset.",
    )
    parser.add_argument(
        "--min-dominant-count",
        type=int,
        default=2,
        help="Minimum number of contracts for the dominant cte_id for a query to be kept in the final dataset.",
    )
    parser.add_argument(
        "--min-query-length",
        type=int,
        default=2,
        help="Minimum normalized query length.",
    )
    args = parser.parse_args()
    if not 0 < args.min_dominant_share <= 1:
        parser.error("--min-dominant-share must be in the range (0, 1]")
    if args.min_dominant_count <= 0:
        parser.error("--min-dominant-count must be greater than 0")
    if args.min_query_length <= 0:
        parser.error("--min-query-length must be greater than 0")
    return args


def load_catalog_ids(path: Path) -> set[str]:
    catalog_ids: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter=";")
        for row in reader:
            if row and row[0].strip():
                catalog_ids.add(row[0].strip())
    return catalog_ids


def is_meaningful_query(query: str, *, min_query_length: int) -> bool:
    if len(query) < min_query_length:
        return False
    return any(char.isalpha() for char in query)


def dataset_split(query: str) -> str:
    bucket = int(hashlib.sha1(query.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 80:
        return "eval"
    return "test"


def aggregate_contracts(
    *,
    contracts_path: Path,
    catalog_ids: set[str],
    min_query_length: int,
) -> tuple[dict[str, QueryAggregate], dict[str, int]]:
    aggregates: dict[str, QueryAggregate] = {}
    stats = {
        "contracts_total": 0,
        "contracts_with_catalog_match": 0,
        "contracts_dropped_empty_query": 0,
        "contracts_dropped_non_meaningful_query": 0,
    }

    with contracts_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter=";")
        for row in reader:
            stats["contracts_total"] += 1
            if len(row) < 3:
                continue
            raw_query = row[0].strip()
            cte_id = row[2].strip()
            if cte_id not in catalog_ids:
                continue
            stats["contracts_with_catalog_match"] += 1
            if not raw_query:
                stats["contracts_dropped_empty_query"] += 1
                continue
            normalized_query = normalize_text(raw_query)
            if not is_meaningful_query(normalized_query, min_query_length=min_query_length):
                stats["contracts_dropped_non_meaningful_query"] += 1
                continue

            aggregate = aggregates.get(normalized_query)
            if aggregate is None:
                aggregate = QueryAggregate(raw_query=raw_query)
                aggregates[normalized_query] = aggregate
            aggregate.add(cte_id=cte_id)

    return aggregates, stats


def build_rows(
    *,
    aggregates: dict[str, QueryAggregate],
    min_dominant_share: float,
    min_dominant_count: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, int]]:
    queries_rows: list[dict[str, object]] = []
    qrels_rows: list[dict[str, object]] = []
    stats = {
        "unique_queries_seen": len(aggregates),
        "queries_kept": 0,
        "queries_dropped_low_confidence": 0,
        "qrels_rows": 0,
    }

    kept_index = 0
    for normalized_query, aggregate in sorted(aggregates.items()):
        ordered_docs = sorted(aggregate.doc_counts.items(), key=lambda item: (-item[1], item[0]))
        dominant_cte_id, dominant_count = ordered_docs[0]
        dominant_share = dominant_count / aggregate.total_contracts
        if dominant_share < min_dominant_share or dominant_count < min_dominant_count:
            stats["queries_dropped_low_confidence"] += 1
            continue

        kept_index += 1
        query_id = f"q{kept_index:06d}"
        split = dataset_split(normalized_query)
        queries_rows.append(
            {
                "query_id": query_id,
                "query": aggregate.raw_query,
                "normalized_query": normalized_query,
                "dominant_cte_id": dominant_cte_id,
                "dominant_contract_count": dominant_count,
                "dominant_contract_share": f"{dominant_share:.6f}",
                "total_contracts": aggregate.total_contracts,
                "distinct_cte_ids": len(ordered_docs),
                "split": split,
            }
        )
        qrels_rows.append(
            {
                "query_id": query_id,
                "doc_id": dominant_cte_id,
                "relevance": 1,
                "contract_count": dominant_count,
                "contract_share": f"{dominant_share:.6f}",
            }
        )

    stats["queries_kept"] = len(queries_rows)
    stats["qrels_rows"] = len(qrels_rows)
    return queries_rows, qrels_rows, stats


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    contracts_path = Path(args.contracts_path)
    catalog_path = Path(args.catalog_path)
    output_dir = Path(args.output_dir)

    catalog_ids = load_catalog_ids(catalog_path)
    aggregates, aggregate_stats = aggregate_contracts(
        contracts_path=contracts_path,
        catalog_ids=catalog_ids,
        min_query_length=args.min_query_length,
    )
    queries_rows, qrels_rows, row_stats = build_rows(
        aggregates=aggregates,
        min_dominant_share=args.min_dominant_share,
        min_dominant_count=args.min_dominant_count,
    )

    write_tsv(output_dir / "queries.tsv", queries_rows)
    write_tsv(output_dir / "qrels.tsv", qrels_rows)

    split_counts = {"eval": 0, "test": 0}
    for row in queries_rows:
        split_counts[str(row["split"])] += 1

    stats = {
        "contracts_path": str(contracts_path),
        "catalog_path": str(catalog_path),
        "catalog_ids": len(catalog_ids),
        "min_dominant_share": args.min_dominant_share,
        "min_dominant_count": args.min_dominant_count,
        "min_query_length": args.min_query_length,
        **aggregate_stats,
        **row_stats,
        "split_counts": split_counts,
    }
    (output_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
