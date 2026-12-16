# Prefect Question 1
# -----------------------------------------------------------------------------
# Q: What is the difference between a @task and a @flow in Prefect? Would you
#    decorate a pure Celsius-to-Fahrenheit helper with @task?
#
# A:
# A @flow is the top-level container for a workflow. It defines the overall
# pipeline: what steps run, in what order, and how data passes between them.
# A flow is the entry point you call or deploy, and Prefect tracks it as a
# single run with its own state (Running, Completed, Failed). Flows can call
# tasks and also other flows (subflows).
#
# A @task is a single, discrete unit of work inside a flow, such as pulling
# data from an API, loading a file, or writing to a database. Prefect tracks
# each task run separately, and tasks can have their own retries, retry
# delays, caching, timeouts, and logging. This makes failures easier to
# isolate: if one step fails, you can see exactly which one and retry just
# that step.
#
# In short: the flow is the orchestrator (the "what and in what order"), and
# tasks are the individual steps it orchestrates (the "do this one thing").
#
# For the Celsius-to-Fahrenheit helper: NO, I would not decorate it with @task.
# It is a pure, in-memory calculation with no I/O, so it has nothing that
# Prefect's task features would help with. It can't fail due to a flaky network
# or file system, so retries are pointless. It is deterministic and nearly
# instant, so caching adds nothing. Making it a task would also add overhead
# (state tracking, extra run records, and clutter in the UI) for no benefit.
# It should stay a plain Python function, called from inside a task or flow.
# Tasks are best reserved for steps worth observing, retrying, or caching.

def celsius_to_fahrenheit(celsius):
    """Plain helper function (intentionally not a @task)."""
    return celsius * 9 / 5 + 32

# Prefect Question 2
# -----------------------------------------------------------------------------
# Decorator for a task named call_api that retries up to 3 times with a
# 30-second delay between attempts.

#@task(name="call_api", retries=3, retry_delay_seconds=30)

# Prefect Question 3
# -----------------------------------------------------------------------------
# A:
# I would open the failed flow run in the Prefect UI and click into the failed
# `transform` task run, then check its Logs. The logs show the error message
# and traceback, which tell me what went wrong and on which line (for example,
# a missing column or bad data).
#
# The point is that the UI lets me pinpoint exactly which step failed and why,
# without rerunning or guessing. `extract` and `load_raw` completed, so the
# problem is isolated to `transform`. `load_enriched` never ran because it
# depends on `transform`'s output, so it is a downstream effect, not a separate
# problem. I fix `transform` and rerun.

# Production Question 1
# -----------------------------------------------------------------------------
# A:
# raise_for_status() raises an HTTPError if the response status code is 4xx or
# 5xx. If the request succeeded, it does nothing.
#
# It is better than `if response.status_code != 200: print("error")` because
# printing only writes a message and the task keeps running as if nothing went
# wrong. Raising an exception makes the task actually fail. It also catches all
# error codes, not just ones that differ from 200.
#
# When the API returns a 500:
# - With print: the task finishes as Completed, returns bad or empty data, and
#   downstream tasks run on it. The pipeline looks successful while the data
#   is wrong (a silent failure).
# - With raise_for_status(): the task is marked Failed, Prefect can retry it,
#   and downstream tasks do not run. The failure is visible and stops bad data
#   from spreading.

# Production Question 2
# -----------------------------------------------------------------------------
# A:
# upsert protects against duplicate rows when the pipeline is re-run. On the
# re-run, load_raw inserts the same data again, but with on_conflict="date",
# rows whose date already exists are updated instead of added a second time.
# The table ends up with exactly one row per date, so the pipeline is safe to
# re-run (idempotent).
#
# With plain insert, the re-run would try to add the same dates again. Depending
# on the table, it would either fail with a unique constraint error (and the
# pipeline would crash at load_raw), or, if there is no constraint, silently
# create duplicate rows that corrupt the data and any results built on it.

# Production Question 3
# -----------------------------------------------------------------------------
from prefect import task, get_run_logger

@task
def load_enriched(enrichment_records):
    get_run_logger().info(f"Upserted {len(enrichment_records)} enrichment records")


# Production Question 4
# -----------------------------------------------------------------------------
# A:
# The incremental check skips records that were already processed, so each
# record is enriched only once no matter how many times the pipeline runs.
# Re-running gives the same end state instead of redoing work, which is what
# makes the pipeline idempotent.
#
# Without it, running the ML and LLM steps on all 365 records every time would:
# - Cost: pay for LLM API calls on records that were already enriched.
# - Time: the pipeline takes far longer, since the slowest steps repeat on
#   every run.
# - Data correctness: LLM output can vary between runs, so previously enriched
#   records could change or be overwritten with different results, making the
#   data inconsistent over time.