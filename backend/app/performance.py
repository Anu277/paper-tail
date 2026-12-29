from __future__ import annotations

import contextvars
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import wraps
from typing import Any, Callable, Iterator


STAGE_LABELS = {
    "intent": "Intent Gate",
    "planner": "Planner",
    "retrieve": "Retrieve",
    "evaluate": "Evaluate",
    "decide": "Decide",
    "citation": "Citation Traversal",
    "verify": "Verify",
    "answer": "Answer Generation",
}


def _safe_error(error: BaseException) -> dict[str, str]:
    message = " ".join(str(error).split())
    return {"type": type(error).__name__, "message": message[:500]}


@dataclass
class StageExecution:
    stage: str
    label: str
    execution: int
    started_ns: int
    ended_ns: int | None = None
    status: str = "running"
    error: dict[str, str] | None = None


@dataclass
class LLMCall:
    call: int
    attempts: int = 0
    status: str = "running"
    error: dict[str, str] | None = None


@dataclass
class RunMetrics:
    source: str
    run_id: str | None = None
    started_ns: int = field(default_factory=time.perf_counter_ns)
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    ended_ns: int | None = None
    status: str = "running"
    error: dict[str, str] | None = None
    stages: list[StageExecution] = field(default_factory=list)
    llm_calls: list[LLMCall] = field(default_factory=list)
    final_state: dict[str, Any] | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def start_stage(self, stage: str) -> StageExecution:
        with self._lock:
            execution = sum(item.stage == stage for item in self.stages) + 1
            event = StageExecution(
                stage=stage,
                label=STAGE_LABELS[stage],
                execution=execution,
                started_ns=time.perf_counter_ns(),
            )
            self.stages.append(event)
            return event

    def finish_stage(
        self, event: StageExecution, error: BaseException | None = None
    ) -> None:
        with self._lock:
            event.ended_ns = time.perf_counter_ns()
            event.status = "failure" if error else "success"
            event.error = _safe_error(error) if error else None

    def start_llm_call(self) -> LLMCall:
        with self._lock:
            call = LLMCall(call=len(self.llm_calls) + 1)
            self.llm_calls.append(call)
            return call

    def record_llm_attempt(self, call: LLMCall) -> None:
        with self._lock:
            call.attempts += 1

    def finish_llm_call(
        self, call: LLMCall, error: BaseException | None = None
    ) -> None:
        with self._lock:
            call.status = "failure" if error else "success"
            call.error = _safe_error(error) if error else None

    def finish(
        self,
        final_state: dict[str, Any] | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.ended_ns = time.perf_counter_ns()
        self.status = "failure" if error else "success"
        self.error = _safe_error(error) if error else None
        self.final_state = final_state

    def _timestamp(self, event_ns: int) -> str:
        elapsed = (event_ns - self.started_ns) / 1_000_000_000
        return (self.started_at + timedelta(seconds=elapsed)).isoformat()

    def _termination_reason(self) -> str:
        if self.status == "failure":
            if any(call.status == "failure" and call.attempts >= 4 for call in self.llm_calls):
                return "llm_retry_budget_exhausted"
            return "failure"
        if not self.final_state:
            return "unknown"
        if self.final_state.get("intent") != "research":
            return "non_research_shortcut"
        iteration = int(self.final_state.get("iteration", 0))
        decision = self.final_state.get("decision")
        if decision == "enough":
            return "evidence_sufficient"
        if iteration >= 3:
            return "iteration_budget_exhausted"
        return "completed_best_effort"

    def to_dict(self) -> dict[str, Any]:
        ended_ns = self.ended_ns or time.perf_counter_ns()
        stage_counts = {
            stage: sum(item.stage == stage for item in self.stages)
            for stage in STAGE_LABELS
        }
        iterations = int((self.final_state or {}).get("iteration", 0))
        attempts = sum(call.attempts for call in self.llm_calls)
        retries = sum(max(0, call.attempts - 1) for call in self.llm_calls)
        return {
            "run_id": self.run_id,
            "source": self.source,
            "status": self.status,
            "started_at": self.started_at.isoformat(),
            "ended_at": self._timestamp(ended_ns),
            "duration_seconds": round((ended_ns - self.started_ns) / 1_000_000_000, 6),
            "error": self.error,
            "stage_executions": [
                {
                    "stage": item.stage,
                    "label": item.label,
                    "execution": item.execution,
                    "started_at": self._timestamp(item.started_ns),
                    "ended_at": self._timestamp(item.ended_ns or ended_ns),
                    "start_offset_seconds": round(
                        (item.started_ns - self.started_ns) / 1_000_000_000, 6
                    ),
                    "end_offset_seconds": round(
                        ((item.ended_ns or ended_ns) - self.started_ns) / 1_000_000_000,
                        6,
                    ),
                    "duration_seconds": round(
                        ((item.ended_ns or ended_ns) - item.started_ns) / 1_000_000_000,
                        6,
                    ),
                    "status": item.status,
                    "error": item.error,
                }
                for item in self.stages
            ],
            "stage_execution_counts": stage_counts,
            "execution_path": [item.stage for item in self.stages],
            "llm_logical_calls": len(self.llm_calls),
            "llm_attempts": attempts,
            "llm_retries": retries,
            "llm_calls": [
                {
                    "call": call.call,
                    "attempts": call.attempts,
                    "retries": max(0, call.attempts - 1),
                    "status": call.status,
                    "error": call.error,
                }
                for call in self.llm_calls
            ],
            "planner_evaluation_iterations": iterations,
            "citation_traversal_queries": stage_counts["citation"],
            "first_pass": iterations <= 1,
            "termination_reason": self._termination_reason(),
        }


_CURRENT_RUN: contextvars.ContextVar[RunMetrics | None] = contextvars.ContextVar(
    "paper_tail_run_metrics", default=None
)


def current_run_metrics() -> RunMetrics | None:
    return _CURRENT_RUN.get()


@contextmanager
def observe_run(metrics: RunMetrics) -> Iterator[RunMetrics]:
    token = _CURRENT_RUN.set(metrics)
    try:
        yield metrics
    finally:
        _CURRENT_RUN.reset(token)


def instrument_stage(stage: str, node: Callable[..., dict]) -> Callable[..., dict]:
    @wraps(node)
    def measured(*args: Any, **kwargs: Any) -> dict:
        metrics = current_run_metrics()
        if metrics is None:
            return node(*args, **kwargs)
        event = metrics.start_stage(stage)
        try:
            result = node(*args, **kwargs)
        except BaseException as error:
            metrics.finish_stage(event, error)
            raise
        metrics.finish_stage(event)
        return result

    return measured
