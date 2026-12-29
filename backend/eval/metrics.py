from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from app.performance import STAGE_LABELS


def percentile(values: list[float], percentile_value: int) -> float | None:
    """Nearest-rank percentile. For small samples, P99 is intentionally the max."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil((percentile_value / 100) * len(ordered)))
    return round(ordered[rank - 1], 6)


def latency_stats(values: list[float], include_p90: bool = True) -> dict[str, Any]:
    stats: dict[str, Any] = {"count": len(values), "p50_seconds": percentile(values, 50)}
    if include_p90:
        stats["p90_seconds"] = percentile(values, 90)
    stats["p99_seconds"] = percentile(values, 99)
    return stats


def summarize_performance(results: list[dict]) -> dict[str, Any]:
    completed = [item for item in results if item["performance"]["status"] == "success"]
    failures = [item for item in results if item["performance"]["status"] != "success"]
    stage_durations: dict[str, list[float]] = defaultdict(list)
    for item in results:
        for event in item["performance"]["stage_executions"]:
            stage_durations[event["stage"]].append(event["duration_seconds"])

    fast_path = [
        item["performance"]["duration_seconds"]
        for item in completed
        if item["performance"]["first_pass"]
    ]
    retry_path = [
        item["performance"]["duration_seconds"]
        for item in completed
        if not item["performance"]["first_pass"]
    ]
    by_iteration: dict[int, list[float]] = defaultdict(list)
    for item in completed:
        performance = item["performance"]
        by_iteration[performance["planner_evaluation_iterations"]].append(
            performance["duration_seconds"]
        )

    timeouts = [
        item["id"]
        for item in failures
        if "timeout" in str(item["performance"].get("error", {})).lower()
    ]
    return {
        "queries": len(results),
        "successful_completions": len(completed),
        "failed_completions": len(failures),
        "incomplete_query_ids": [item["id"] for item in failures],
        "timeout_query_ids": timeouts,
        "end_to_end": latency_stats(
            [item["performance"]["duration_seconds"] for item in completed]
        ),
        "per_stage": {
            stage: {
                "label": STAGE_LABELS[stage],
                **latency_stats(stage_durations.get(stage, []), include_p90=False),
            }
            for stage in STAGE_LABELS
        },
        "fast_path": latency_stats(fast_path),
        "retry_path": latency_stats(retry_path),
        "by_iterations": {
            str(iterations): latency_stats(durations)
            for iterations, durations in sorted(by_iteration.items())
        },
        "total_llm_logical_calls": sum(
            item["performance"]["llm_logical_calls"] for item in results
        ),
        "total_llm_attempts": sum(item["performance"]["llm_attempts"] for item in results),
        "total_llm_retries": sum(item["performance"]["llm_retries"] for item in results),
        "termination_reasons": {
            reason: sum(
                item["performance"]["termination_reason"] == reason for item in results
            )
            for reason in sorted(
                {item["performance"]["termination_reason"] for item in results}
            )
        },
    }


def summarize_quality(results: list[dict]) -> dict[str, Any]:
    evaluated = [item for item in results if item.get("precision") is not None]

    def quality_for(items: list[dict]) -> dict[str, Any]:
        fact_scores = [item["fact_coverage"] for item in items if item["fact_coverage"] is not None]
        return {
            "evaluated_queries": len(items),
            "avg_precision": round(sum(item["precision"] for item in items) / len(items), 3)
            if items
            else None,
            "avg_recall": round(sum(item["recall"] for item in items) / len(items), 3)
            if items
            else None,
            "avg_fact_coverage": round(sum(fact_scores) / len(fact_scores), 3)
            if fact_scores
            else None,
            "citation_checks_passed": sum(item["citation_check_ok"] for item in items),
            "citation_checks_total": len(items),
            "unsupported_claim_query_ids": [
                item["id"] for item in items if item["false_positives"]
            ],
            "failed_quality_query_ids": [
                item["id"]
                for item in items
                if item["false_negatives"]
                or item["false_positives"]
                or item["facts_missing"]
                or not item["citation_check_ok"]
            ],
        }

    first_pass = [item for item in evaluated if item["performance"]["first_pass"]]
    retry_path = [item for item in evaluated if not item["performance"]["first_pass"]]
    return {
        "overall": quality_for(evaluated),
        "first_pass": quality_for(first_pass),
        "retry_path": quality_for(retry_path),
    }


def analyze_results(results: list[dict], performance: dict[str, Any]) -> dict[str, Any]:
    completed = [item for item in results if item["performance"]["status"] == "success"]
    slowest = max(
        completed,
        key=lambda item: item["performance"]["duration_seconds"],
        default=None,
    )
    ranked_stages = sorted(
        (
            {
                "stage": stage,
                "label": stats["label"],
                "p50_seconds": stats["p50_seconds"],
                "p99_seconds": stats["p99_seconds"],
                "executions": stats["count"],
            }
            for stage, stats in performance["per_stage"].items()
            if stats["count"]
        ),
        key=lambda item: item["p99_seconds"],
        reverse=True,
    )
    return {
        "stage_bottlenecks_by_p99": ranked_stages,
        "slowest_successful_query": (
            {
                "id": slowest["id"],
                "duration_seconds": slowest["performance"]["duration_seconds"],
                "iterations": slowest["performance"]["planner_evaluation_iterations"],
                "llm_retries": slowest["performance"]["llm_retries"],
                "execution_path": slowest["performance"]["execution_path"],
            }
            if slowest
            else None
        ),
        "p99_interpretation": (
            "Nearest-rank P99 is the observed maximum because fewer than 100 successful "
            "queries were measured; it is retained, not trimmed. Inspect the slowest query's "
            "iterations, LLM retries, and execution path before attributing the value."
            if 0 < performance["successful_completions"] < 100
            else "Nearest-rank P99 over all successful queries; no outliers were removed."
        ),
    }
