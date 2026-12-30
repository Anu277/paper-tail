# PaperTail Benchmark Report

## Methodology

- Dataset: `eval.golden_set.GOLDEN_SET` (1 requested queries).
- Timer: time.perf_counter_ns monotonic wall-clock.
- Percentiles: nearest-rank; P99 is the maximum for samples under 100.
- Includes graph execution, lazy initialization, retrieval, LLM network time, and retry backoff.
- Excludes FastAPI parsing and client response-transfer time; the first query includes cold caches.

## Results

- Completed: 1/1; failures: 0; timeouts: 0.
- End-to-end latency: P50=113.626416s, P90=113.626416s, P99=113.626416s.
- Quality (1 evaluated): precision=1.0, recall=1.0, fact coverage=1.0, citation checks=1/1.

## Bottlenecks

- Retrieve: P50=107.662175s, P99=107.662175s across 1 executions.
- Answer Generation: P50=1.713945s, P99=1.713945s across 1 executions.
- Evaluate: P50=1.526011s, P99=1.526011s across 1 executions.

## Limitations

- Nearest-rank P99 is the observed maximum because fewer than 100 successful queries were measured; it is retained, not trimmed. Inspect the slowest query's iterations, LLM retries, and execution path before attributing the value.
- Quality results apply only to the checked-in golden set and current corpus/model configuration.
- This run is sequential and does not measure concurrent-load throughput or queueing.

## Resume Bullets

- Instrumented an 8-stage LangGraph RAG pipeline and benchmarked 1 successful golden-set queries at P50 113.63s, P90 113.63s, and P99 113.63s end-to-end latency (nearest-rank, sample-specific).
- Measured answer quality on 1 completed queries: precision 1.0, recall 1.0, fact coverage 1.0, and citation checks 1/1 (does not imply broader generalization).
