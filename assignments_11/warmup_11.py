"""Week 11 warmup: Prefect orchestration and production ETL patterns."""

from __future__ import annotations

from prefect import task
from prefect.logging import get_run_logger


# --- Prefect Question 1: tasks, flows, and pure helpers ---
# A Prefect task is one focused unit of work that Prefect can observe, retry,
# cache, and show independently in a flow run. A flow coordinates tasks and
# makes their order and data dependencies visible as one pipeline execution. I
# would leave a Celsius-to-Fahrenheit helper as a normal Python function because
# it is a tiny, deterministic, in-memory calculation with no I/O or useful retry
# boundary. Turning every helper into a task would add orchestration overhead and
# clutter the UI without improving reliability or observability.


# --- Prefect Question 2: retry decorator ---
# Prefect interprets retries=3 as three retries after the initial attempt.
# @task(name="call_api", retries=3, retry_delay_seconds=30)


# --- Prefect Question 3: diagnosing a failed transform ---
# I would open the failed flow run, select the red transform task run, and inspect
# its Logs and task-run details. The logs should show the last successful progress
# message, the exception type and message, a traceback pointing to the failing
# line, timestamps, and any earlier retry attempts. I would also compare the
# transform start/end timing with the completed extract and load_raw tasks. The
# missing load_enriched task is expected because Prefect does not run a downstream
# dependency after transform fails.


# --- Production Question 1: raise_for_status ---
# raise_for_status() raises an HTTPError for a 4xx or 5xx response, so Prefect can
# mark the task failed, apply its retry policy, display the exception, and prevent
# downstream tasks from consuming an error page as data. Merely printing "error"
# leaves the task in normal control flow unless the code explicitly raises or
# returns, so Prefect may mark it Completed and downstream tasks may run with an
# empty or malformed payload. With a 500 response, raise_for_status() therefore
# creates a visible, retryable failure; the print-only version risks silent data
# corruption and a misleadingly successful flow run.


# --- Production Question 2: idempotent raw upserts ---
# Upsert with on_conflict="date" lets a rerun update the same calendar rows rather
# than creating duplicates or failing on their unique date keys. If the earlier
# run loaded weather_raw and then failed during transform, the fixed rerun can
# safely repeat load_raw and leave one current row per date. Plain insert would
# usually raise a duplicate-key error on those dates, preventing the flow from
# reaching transform; without a uniqueness constraint it could create duplicate
# raw records and make later inference ambiguous.


# --- Production Question 3: structured log stub ---
@task
def log_enrichment_upsert(enrichment_records: list) -> None:
    get_run_logger().info("Upserted %d enrichment records.", len(enrichment_records))


# --- Production Question 4: incremental processing ---
# The transform's incremental check compares incoming dates with dates already
# stored in weather_enriched and sends only missing dates through the classifier
# and LLM. This supports idempotency because a normal rerun preserves completed
# enrichments instead of generating different prose and overwriting them. Without
# the check, every run would repeat 365 paid API calls, spend several extra
# minutes, and consume avoidable quota. Nondeterministic LLM text could also
# replace useful summaries with different or fallback content even though the raw
# weather had not changed. Upsert would prevent duplicate keys, but it would not
# protect against that wasted work or unnecessary overwrites.


def main() -> None:
    """Confirm that the warmup definitions load without running a Prefect task."""
    print("Week 11 warmup loaded successfully.")
    print("Concept answers and requested Prefect examples are in the source.")


if __name__ == "__main__":
    main()
