import time
import unittest

from app.performance import RunMetrics, instrument_stage, observe_run
from eval.metrics import percentile, summarize_performance


class PerformanceInstrumentationTests(unittest.TestCase):
    def test_repeated_and_conditional_stages_are_counted(self) -> None:
        metrics = RunMetrics(source="test", run_id="conditional")

        def successful_node(state: dict) -> dict:
            time.sleep(0.001)
            return state

        planner = instrument_stage("planner", successful_node)
        evaluate = instrument_stage("evaluate", successful_node)
        citation = instrument_stage("citation", successful_node)

        with observe_run(metrics):
            planner({})
            evaluate({})
            citation({})
            evaluate({})
        metrics.finish(final_state={"intent": "research", "iteration": 2, "decision": "enough"})

        report = metrics.to_dict()
        self.assertEqual(report["stage_execution_counts"]["planner"], 1)
        self.assertEqual(report["stage_execution_counts"]["evaluate"], 2)
        self.assertEqual(report["citation_traversal_queries"], 1)
        self.assertEqual(
            report["execution_path"], ["planner", "evaluate", "citation", "evaluate"]
        )
        self.assertTrue(all(event["duration_seconds"] > 0 for event in report["stage_executions"]))

    def test_skipped_stage_has_zero_executions(self) -> None:
        metrics = RunMetrics(source="test")
        intent = instrument_stage("intent", lambda state: state)
        with observe_run(metrics):
            intent({})
        metrics.finish(final_state={"intent": "greeting", "iteration": 0, "decision": ""})

        report = metrics.to_dict()
        self.assertEqual(report["stage_execution_counts"]["citation"], 0)
        self.assertEqual(report["termination_reason"], "non_research_shortcut")
        self.assertTrue(report["first_pass"])

    def test_failed_stage_records_error_and_request_failure(self) -> None:
        metrics = RunMetrics(source="test")

        def fail(_: dict) -> dict:
            raise ValueError("retrieval failed")

        retrieve = instrument_stage("retrieve", fail)
        with self.assertRaisesRegex(ValueError, "retrieval failed"):
            with observe_run(metrics):
                retrieve({})
        error = ValueError("retrieval failed")
        metrics.finish(error=error)

        report = metrics.to_dict()
        self.assertEqual(report["status"], "failure")
        self.assertEqual(report["stage_executions"][0]["status"], "failure")
        self.assertEqual(report["stage_executions"][0]["error"]["type"], "ValueError")

    def test_llm_retries_and_retry_budget_exhaustion(self) -> None:
        metrics = RunMetrics(source="test")
        call = metrics.start_llm_call()
        for _ in range(4):
            metrics.record_llm_attempt(call)
        error = RuntimeError("model unavailable")
        metrics.finish_llm_call(call, error)
        metrics.finish(error=error)

        report = metrics.to_dict()
        self.assertEqual(report["llm_logical_calls"], 1)
        self.assertEqual(report["llm_attempts"], 4)
        self.assertEqual(report["llm_retries"], 3)
        self.assertEqual(report["termination_reason"], "llm_retry_budget_exhausted")

    def test_iteration_budget_termination(self) -> None:
        metrics = RunMetrics(source="test")
        metrics.finish(
            final_state={"intent": "research", "iteration": 3, "decision": "missing"}
        )
        report = metrics.to_dict()
        self.assertFalse(report["first_pass"])
        self.assertEqual(report["termination_reason"], "iteration_budget_exhausted")


class PerformanceSummaryTests(unittest.TestCase):
    def test_nearest_rank_percentiles_keep_outliers(self) -> None:
        self.assertEqual(percentile([1.0, 2.0, 100.0], 50), 2.0)
        self.assertEqual(percentile([1.0, 2.0, 100.0], 99), 100.0)

    def test_fast_and_retry_paths_are_separate(self) -> None:
        def result(case_id: str, duration: float, iterations: int) -> dict:
            return {
                "id": case_id,
                "performance": {
                    "status": "success",
                    "duration_seconds": duration,
                    "stage_executions": [],
                    "first_pass": iterations == 1,
                    "planner_evaluation_iterations": iterations,
                    "llm_logical_calls": 1,
                    "llm_attempts": 1,
                    "llm_retries": 0,
                    "termination_reason": "evidence_sufficient",
                    "error": None,
                },
            }

        summary = summarize_performance([result("fast", 1.0, 1), result("retry", 5.0, 2)])
        self.assertEqual(summary["fast_path"]["p50_seconds"], 1.0)
        self.assertEqual(summary["retry_path"]["p50_seconds"], 5.0)
        self.assertEqual(summary["by_iterations"]["2"]["count"], 1)


if __name__ == "__main__":
    unittest.main()
