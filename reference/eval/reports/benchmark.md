# PaperTail Benchmark Report

## Methodology

- Dataset: `eval.golden_set.GOLDEN_SET` (11 requested queries).
- Timer: time.perf_counter_ns monotonic wall-clock.
- Percentiles: nearest-rank; P99 is the maximum for samples under 100.
- Includes graph execution, lazy initialization, retrieval, LLM network time, and retry backoff.
- Excludes FastAPI parsing and client response-transfer time; the first query includes cold caches.

## Results

- Completed: 8/9; failures: 1; timeouts: 0.
- End-to-end latency: P50=80.874978s, P90=165.445316s, P99=165.445316s.
- Quality (8 evaluated): precision=1.0, recall=1.0, fact coverage=1.0, citation checks=7/8.

## Bottlenecks

- Decide: P50=29.034048s, P99=41.924835s across 15 executions.
- Answer Generation: P50=24.203437s, P99=36.902541s across 8 executions.
- Intent Gate: P50=19.601852s, P99=32.476332s across 9 executions.

## Limitations

- Nearest-rank P99 is the observed maximum because fewer than 100 successful queries were measured; it is retained, not trimmed. Inspect the slowest query's iterations, LLM retries, and execution path before attributing the value.
- Quality results apply only to the checked-in golden set and current corpus/model configuration.
- This run is sequential and does not measure concurrent-load throughput or queueing.

## Resume Bullets

- Instrumented an 8-stage LangGraph RAG pipeline and benchmarked 8 successful golden-set queries at P50 80.87s, P90 165.45s, and P99 165.45s end-to-end latency (nearest-rank, sample-specific).
- Measured answer quality on 8 completed queries: precision 1.0, recall 1.0, fact coverage 1.0, and citation checks 7/8 (does not imply broader generalization).
