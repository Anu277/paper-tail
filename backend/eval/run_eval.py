"""Run the golden dataset through the real agent and save quality/performance results.

Run: uv run python -m eval.run_eval --output eval/reports/benchmark.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

from app.agent.graph import build_graph
from app.api.routes.research import _initial_state
from app.config.settings import get_settings
from app.observability import setup_tracing, trace_tags
from app.performance import RunMetrics, observe_run
from eval.golden_set import GOLDEN_SET
from eval.metrics import analyze_results, summarize_performance, summarize_quality

setup_tracing()

DEFAULT_REPORT_PATH = Path(__file__).parent / "reports" / "benchmark.json"


def score_case(case: dict, final_state: dict) -> dict:
    expected = set(case["expected_paper_ids"])
    cited = set(final_state["claims_by_paper"].keys())
    true_positives = expected & cited
    false_negatives = expected - cited
    false_positives = cited - expected

    if expected:
        precision = len(true_positives) / len(cited) if cited else 0.0
        recall = len(true_positives) / len(expected)
    else:
        precision = 1.0 if not cited else 0.0
        recall = 1.0

    report_lower = final_state["final_report"].lower()
    expected_facts = case["expected_facts"]
    facts_found = [fact for fact in expected_facts if fact.lower() in report_lower]
    facts_missing = [fact for fact in expected_facts if fact.lower() not in report_lower]
    fact_coverage = len(facts_found) / len(expected_facts) if expected_facts else None
    citation_fired = any(
        evidence.get("source") == "citation" for evidence in final_state["evidence"]
    )

    return {
        "id": case["id"],
        "question": case["question"],
        "expected_paper_ids": sorted(expected),
        "cited_paper_ids": sorted(cited),
        "true_positives": sorted(true_positives),
        "false_negatives": sorted(false_negatives),
        "false_positives": sorted(false_positives),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "facts_found": facts_found,
        "facts_missing": facts_missing,
        "fact_coverage": round(fact_coverage, 3) if fact_coverage is not None else None,
        "expects_citation": case["expects_citation"],
        "citation_fired": citation_fired,
        "citation_check_ok": (
            citation_fired == case["expects_citation"] if case["expects_citation"] else True
        ),
        "iterations": final_state["iteration"],
        "decision": final_state["decision"],
        "final_report": final_state["final_report"],
    }


def build_report(results: list[dict], requested_cases: int, stopped_early: bool) -> dict:
    settings = get_settings()
    performance = summarize_performance(results)
    quality = summarize_quality(results)
    completed = performance["successful_completions"]
    resume_bullets = []
    if completed:
        end_to_end = performance["end_to_end"]
        quality_overall = quality["overall"]
        resume_bullets = [
            (
                f"Instrumented an 8-stage LangGraph RAG pipeline and benchmarked {completed} "
                f"successful golden-set queries at P50 {end_to_end['p50_seconds']:.2f}s, "
                f"P90 {end_to_end['p90_seconds']:.2f}s, and P99 {end_to_end['p99_seconds']:.2f}s "
                "end-to-end latency (nearest-rank, sample-specific)."
            ),
            (
                f"Measured answer quality on {quality_overall['evaluated_queries']} completed "
                f"queries: precision {quality_overall['avg_precision']}, recall "
                f"{quality_overall['avg_recall']}, fact coverage "
                f"{quality_overall['avg_fact_coverage']}, and citation checks "
                f"{quality_overall['citation_checks_passed']}/"
                f"{quality_overall['citation_checks_total']} (does not imply broader generalization)."
            ),
        ]
    report = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "methodology": {
            "dataset": "eval.golden_set.GOLDEN_SET",
            "requested_cases": requested_cases,
            "percentile_method": "nearest-rank; P99 is the maximum for samples under 100",
            "timer": "time.perf_counter_ns monotonic wall-clock",
            "includes": [
                "all LangGraph node execution",
                "retrieval/index loading",
                "model initialization when incurred during the measured query",
                "LLM network requests and retry backoff",
            ],
            "excludes": ["FastAPI request parsing", "HTTP response transfer to client"],
            "cold_start_policy": "one process; first query includes lazy initialization/cold caches",
            "model": settings.groq_model,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "performance": performance,
        "quality": quality,
        "analysis": analyze_results(results, performance),
        "suggested_resume_bullets": resume_bullets,
        "results": results,
        "stopped_early": stopped_early,
    }
    return report


def render_markdown(report: dict) -> str:
    performance = report["performance"]
    quality = report["quality"]["overall"]
    latency = performance["end_to_end"]
    bottlenecks = report["analysis"]["stage_bottlenecks_by_p99"][:3]
    lines = [
        "# PaperTail Benchmark Report",
        "",
        "## Methodology",
        "",
        f"- Dataset: `{report['methodology']['dataset']}` ({report['methodology']['requested_cases']} requested queries).",
        f"- Timer: {report['methodology']['timer']}.",
        f"- Percentiles: {report['methodology']['percentile_method']}.",
        "- Includes graph execution, lazy initialization, retrieval, LLM network time, and retry backoff.",
        "- Excludes FastAPI parsing and client response-transfer time; the first query includes cold caches.",
        "",
        "## Results",
        "",
        f"- Completed: {performance['successful_completions']}/{performance['queries']}; failures: {performance['failed_completions']}; timeouts: {len(performance['timeout_query_ids'])}.",
        f"- End-to-end latency: P50={latency['p50_seconds']}s, P90={latency['p90_seconds']}s, P99={latency['p99_seconds']}s.",
        f"- Quality ({quality['evaluated_queries']} evaluated): precision={quality['avg_precision']}, recall={quality['avg_recall']}, fact coverage={quality['avg_fact_coverage']}, citation checks={quality['citation_checks_passed']}/{quality['citation_checks_total']}.",
        "",
        "## Bottlenecks",
        "",
    ]
    lines.extend(
        f"- {item['label']}: P50={item['p50_seconds']}s, P99={item['p99_seconds']}s across {item['executions']} executions."
        for item in bottlenecks
    )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            f"- {report['analysis']['p99_interpretation']}",
            "- Quality results apply only to the checked-in golden set and current corpus/model configuration.",
            "- This run is sequential and does not measure concurrent-load throughput or queueing.",
            "",
            "## Resume Bullets",
            "",
        ]
    )
    lines.extend(f"- {bullet}" for bullet in report["suggested_resume_bullets"])
    return "\n".join(lines) + "\n"


def save_report(path: Path, results: list[dict], requested_cases: int, stopped_early: bool) -> None:
    report = build_report(results, requested_cases, stopped_early)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    path.with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue after a failed case; disabled by default to avoid burning quota.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cases = GOLDEN_SET[: args.limit] if args.limit else GOLDEN_SET
    graph = build_graph()
    results: list[dict] = []
    stopped_early = False

    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] {case['id']}: {case['question'][:70]!r}")
        metrics = RunMetrics(source="benchmark", run_id=case["id"])
        try:
            with observe_run(metrics), trace_tags("eval", case["id"]):
                final_state = graph.invoke(
                    _initial_state(case["question"]),
                    config={
                        "run_name": f"eval: {case['id']}",
                        "tags": ["eval", case["id"]],
                    },
                )
        except BaseException as error:
            metrics.finish(error=error)
            results.append(
                {
                    "id": case["id"],
                    "question": case["question"],
                    "precision": None,
                    "recall": None,
                    "fact_coverage": None,
                    "performance": metrics.to_dict(),
                }
            )
            print(f"  FAILED after {metrics.to_dict()['duration_seconds']:.1f}s: {error}")
            save_report(args.output, results, len(cases), stopped_early=not args.continue_on_error)
            if not args.continue_on_error:
                stopped_early = True
                break
            continue

        metrics.finish(final_state=final_state)
        result = score_case(case, final_state)
        result["performance"] = metrics.to_dict()
        results.append(result)
        print(
            f"  precision={result['precision']} recall={result['recall']} "
            f"fact_coverage={result['fact_coverage']} iterations={result['iterations']} "
            f"({result['performance']['duration_seconds']:.1f}s)"
        )
        save_report(args.output, results, len(cases), stopped_early=False)

    save_report(args.output, results, len(cases), stopped_early=stopped_early)
    report = build_report(results, len(cases), stopped_early)
    print("\n=== PERFORMANCE ===")
    print(json.dumps(report["performance"], indent=2))
    print("\n=== QUALITY ===")
    print(json.dumps(report["quality"], indent=2))
    print(f"\nFull report saved to {args.output}")
    if stopped_early:
        sys.exit(1)


if __name__ == "__main__":
    main()
