"""Week 10 warmup: choose the right transform tool and retry LLM calls."""

from __future__ import annotations

import time
from typing import Any


OPENAI_MODEL = "gpt-4o-mini"


# --- Warmup Question 1: ML and LLM responsibilities ---
# The trained classifier receives four structured numeric weather features and
# produces a reproducible binary good/skip label plus a probability for the
# positive class. The LLM receives those facts and produces a concise,
# human-readable running recommendation. The classifier is appropriate for the
# decision because it is fast, inexpensive, deterministic, and evaluated on
# labeled examples, while the LLM is appropriate for wording because it can
# explain structured facts naturally. If their roles were swapped, an LLM could
# make inconsistent binary decisions that are harder to evaluate and reproduce.
# The sklearn model also cannot be swapped into the writing role because a
# numeric classification Pipeline has no ability to generate language.


# --- Warmup Question 2: choosing a tool ---
# 1. Deterministic code should convert "2023-07-04" to a day of the week because
#    date parsing has one exact, inexpensive, and testable answer.
# 2. An LLM should classify seniority in a freeform job posting because the task
#    requires interpreting varied natural-language responsibilities and context.
# 3. A trained ML model should predict churn from 15 numeric features because a
#    labeled structured dataset supports fast, repeatable predictive inference.
# 4. An LLM should normalize open-ended city-name variants because it can
#    interpret aliases and inconsistent natural-language formats not in a fixed map.
# 5. Deterministic code should sum revenue because arithmetic has an exact answer
#    and an LLM would be slower, more expensive, and less reliable.


# --- Warmup Question 3: incremental processing ---
# Incremental processing compares source dates with dates already written to the
# destination and processes only new records. Reprocessing all 365 source days
# would repeat every paid LLM call, add several minutes of latency, and waste API
# quota. Upsert would prevent duplicate primary keys, but nondeterministic LLM
# responses could still overwrite good summaries with different or failed text;
# plain inserts could instead fail or create duplicates if the schema allowed it.
# Skipping completed dates therefore protects both cost and data correctness.


# --- Warmup Question 4: alternative two-sentence prompt ---
TWO_SENTENCE_SYSTEM_PROMPT = (
    "You write running recommendations for a daily weather app. "
    "Write exactly two sentences with no bullets or headers. "
    "The first sentence must state whether the model predicts that the day is "
    "good for running, and the second sentence must explain why using the "
    "provided temperatures, precipitation, wind, and confidence."
)

# The one-sentence validator would need to count sentence boundaries and require
# exactly two complete sentences instead of one. It should still reject blank
# text, bullets, headers, fragments, and responses with more than two sentences.


# --- Warmup Question 5: retry helper ---
def call_with_retry(
    client: Any,
    messages: list[dict[str, str]],
    max_retries: int = 3,
) -> Any | None:
    """Try at most ``max_retries`` API calls, waiting between failures."""
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1.")

    for attempt in range(1, max_retries + 1):
        try:
            return client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=messages,
                max_tokens=100,
            )
        except Exception as error:  # A pipeline must survive transient SDK errors.
            print(
                f"OpenAI attempt {attempt}/{max_retries} failed: "
                f"{type(error).__name__}: {error}"
            )
            if attempt < max_retries:
                time.sleep(2)

    return None


# In production I would use this helper for transient network failures, timeouts,
# and rate limits, together with structured logging and exponential backoff. I
# would not repeatedly retry permanent errors such as an invalid key or exhausted
# billing balance; those should alert an operator and use a documented fallback.


def main() -> None:
    """Print the alternative prompt without making a paid API request."""
    print("=== Week 10 warmup ===")
    print("Alternative two-sentence system prompt:")
    print(TWO_SENTENCE_SYSTEM_PROMPT)
    print("\nRetry helper defined; no live API call is made by this warmup.")


if __name__ == "__main__":
    main()
