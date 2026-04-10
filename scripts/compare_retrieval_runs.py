#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

EXPERIMENTS_ROOT = Path("artifacts/experiments")
TIMESTAMP_PATTERN = re.compile(r"(\d{8}T\d{6}Z)")

DEFAULT_METRICS = [
    "hit@5",
    "hit@10",
    "recall@5",
    "recall@10",
    "rr@5",
    "rr@10",
    "ndcg@5",
    "ndcg@10",
]


@dataclass(slots=True)
class QueryMetric:
    query_id: str
    value: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare two retrieval runs and estimate statistical significance")
    parser.add_argument("--baseline", required=True, help="Path to baseline *_per_query.jsonl")
    parser.add_argument("--candidate", required=True, help="Path to candidate *_per_query.jsonl")
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance threshold",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=100000,
        help="Monte Carlo iterations for the paired randomization test when exact enumeration is too large",
    )
    parser.add_argument(
        "--exact-threshold",
        type=int,
        default=20,
        help="Use exact sign-flip enumeration when the number of non-zero paired differences is at most this value",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for Monte Carlo estimation",
    )
    parser.add_argument(
        "--output-json",
        help="Path to write comparison summary JSON. If omitted, a timestamped file is created automatically.",
    )
    parser.add_argument(
        "--experiment-name",
        help="Experiment folder name under artifacts/experiments. Defaults to the candidate experiment when inferable.",
    )
    args = parser.parse_args()
    if not 0 < args.alpha < 1:
        parser.error("--alpha must be in the range (0, 1)")
    if args.iterations <= 0:
        parser.error("--iterations must be greater than 0")
    if args.exact_threshold < 0:
        parser.error("--exact-threshold must be greater than or equal to 0")
    return args


def load_metric_file(path: Path, *, metrics: list[str]) -> dict[str, dict[str, QueryMetric]]:
    rows: dict[str, dict[str, QueryMetric]] = {metric: {} for metric in metrics}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            query_id = payload["query_id"]
            for metric in metrics:
                if metric not in payload:
                    raise KeyError(f"{path}:{line_number} does not contain metric {metric!r}")
                rows[metric][query_id] = QueryMetric(query_id=query_id, value=float(payload[metric]))
    return rows


def paired_randomization_p_value(
    deltas: list[float],
    *,
    iterations: int,
    exact_threshold: int,
    seed: int,
) -> tuple[float, str]:
    non_zero = [delta for delta in deltas if delta != 0.0]
    observed = abs(sum(non_zero))
    if not non_zero:
        return 1.0, "degenerate"

    n = len(non_zero)
    if n <= exact_threshold:
        extreme = 0
        total = 1 << n
        for mask in range(total):
            randomized_sum = 0.0
            for index, delta in enumerate(non_zero):
                sign = 1.0 if ((mask >> index) & 1) == 1 else -1.0
                randomized_sum += sign * delta
            if abs(randomized_sum) >= observed:
                extreme += 1
        return extreme / total, "exact"

    rng = random.Random(seed)
    extreme = 0
    for _ in range(iterations):
        randomized_sum = 0.0
        for delta in non_zero:
            randomized_sum += delta if rng.random() >= 0.5 else -delta
        if abs(randomized_sum) >= observed:
            extreme += 1
    return (extreme + 1) / (iterations + 1), "monte_carlo"


def summarize_pairwise_deltas(deltas: list[float]) -> dict[str, float]:
    if not deltas:
        return {
            "count": 0.0,
            "mean_delta": 0.0,
            "improved": 0.0,
            "degraded": 0.0,
            "unchanged": 0.0,
        }
    improved = sum(1 for delta in deltas if delta > 0)
    degraded = sum(1 for delta in deltas if delta < 0)
    unchanged = sum(1 for delta in deltas if delta == 0)
    return {
        "count": float(len(deltas)),
        "mean_delta": mean(deltas),
        "improved": float(improved),
        "degraded": float(degraded),
        "unchanged": float(unchanged),
    }


def resolve_experiment_name(raw_name: str | None, *, candidate_path: Path) -> str:
    if raw_name:
        return raw_name
    parts = candidate_path.parts
    root_parts = EXPERIMENTS_ROOT.parts
    for index in range(len(parts) - len(root_parts)):
        if parts[index : index + len(root_parts)] == root_parts:
            experiment_index = index + len(root_parts)
            if experiment_index < len(parts):
                return parts[experiment_index]
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def experiment_dir(experiment_name: str) -> Path:
    return EXPERIMENTS_ROOT / experiment_name


def extract_timestamp_from_candidate(candidate_path: Path) -> str | None:
    for part in reversed(candidate_path.parts):
        match = TIMESTAMP_PATTERN.search(part)
        if match is not None:
            return match.group(1)
    return None


def resolve_output_json_path(raw_path: str | None, *, experiment_name: str, candidate_path: Path) -> Path:
    if raw_path:
        return Path(raw_path)
    timestamp = extract_timestamp_from_candidate(candidate_path) or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return experiment_dir(experiment_name) / f"compare_{timestamp}.json"


def main() -> int:
    args = parse_args()
    baseline_path = Path(args.baseline)
    candidate_path = Path(args.candidate)
    baseline = load_metric_file(baseline_path, metrics=DEFAULT_METRICS)
    candidate = load_metric_file(candidate_path, metrics=DEFAULT_METRICS)

    baseline_ids = set(baseline[DEFAULT_METRICS[0]])
    candidate_ids = set(candidate[DEFAULT_METRICS[0]])
    if baseline_ids != candidate_ids:
        missing_in_candidate = sorted(baseline_ids - candidate_ids)
        missing_in_baseline = sorted(candidate_ids - baseline_ids)
        raise SystemExit(
            "Query sets do not match.\n"
            f"Missing in candidate: {len(missing_in_candidate)}\n"
            f"Missing in baseline: {len(missing_in_baseline)}"
        )

    query_ids = sorted(baseline_ids)
    metric_results: dict[str, object] = {}
    significant_metrics: list[str] = []
    for metric in DEFAULT_METRICS:
        baseline_values = [baseline[metric][query_id].value for query_id in query_ids]
        candidate_values = [candidate[metric][query_id].value for query_id in query_ids]
        deltas = [cand - base for base, cand in zip(baseline_values, candidate_values, strict=True)]
        p_value, method = paired_randomization_p_value(
            deltas,
            iterations=args.iterations,
            exact_threshold=args.exact_threshold,
            seed=args.seed,
        )
        summary = summarize_pairwise_deltas(deltas)
        metric_result = {
            "p_value": p_value,
            "statistically_significant": p_value < args.alpha,
            "direction": "improved"
            if summary["mean_delta"] > 0
            else "degraded"
            if summary["mean_delta"] < 0
            else "equal",
            "baseline_mean": mean(baseline_values) if baseline_values else 0.0,
            "candidate_mean": mean(candidate_values) if candidate_values else 0.0,
            **summary,
            "evaluation_method": method,
        }
        metric_results[metric] = metric_result
        if metric_result["statistically_significant"]:
            significant_metrics.append(metric)

    result = {
        "baseline": str(baseline_path),
        "candidate": str(candidate_path),
        "alpha": args.alpha,
        "test": "paired_randomization",
        "metrics": metric_results,
        "significant_metrics": significant_metrics,
    }

    experiment_name = resolve_experiment_name(args.experiment_name, candidate_path=candidate_path)
    experiment_root = experiment_dir(experiment_name)
    output_path = resolve_output_json_path(
        args.output_json, experiment_name=experiment_name, candidate_path=candidate_path
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result["experiment_name"] = experiment_name
    result["experiment_dir"] = str(experiment_root)
    result["output_json"] = str(output_path)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
