# Performance and Quality Benchmarking

The benchmark runs the checked-in 11-query golden set through the real compiled
LangGraph workflow. It preserves the existing precision, recall, fact-coverage,
and citation-check definitions in `golden_set.py`.

## Commands

Run deterministic instrumentation tests:

```bash
uv run python -m unittest discover -s tests -v
```

Run the complete live benchmark from `backend/`:

```bash
uv run python -m eval.run_eval --output eval/reports/benchmark.json
```

For a smoke run, add `--limit 1`. By default the benchmark stops after a failed
query to protect the model quota while preserving all measurements collected so
far. Use `--continue-on-error` only when independent later cases should still run.

The command writes both machine-readable `benchmark.json` and a concise
`benchmark.md`. Re-running the same command overwrites those two files. The raw
JSON contains every request and stage execution, including failures; no outlier
is removed.

## Measurement Boundary

Durations use `time.perf_counter_ns()`. End-to-end benchmark latency starts
immediately before `graph.invoke()` and ends after its final state or exception.
It includes lazy model/index initialization, retrieval, all model network calls,
and retry backoff incurred within that interval. It excludes FastAPI parsing and
HTTP transfer to a client. The first case in the one-process run includes cold
caches; later cases may reuse cached models and indexes.

Operational API runs emit one structured `performance_metrics=...` log entry per
completed or failed request. Those logs contain run IDs and measurements, but not
query text.
