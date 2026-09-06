# Video link: https://drive.google.com/file/d/1HN5NKQYRDRZDHXQvMHcYfS5eHgebxWzw/view?usp=sharing
"""Run the Week 10 ML plus LLM transform and load Supabase enrichments."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from supabase import Client, create_client


SCRIPT_DIR = Path(__file__).resolve().parent
ASSIGNMENT_ENV_PATH = SCRIPT_DIR / ".env"
REPOSITORY_ENV_PATH = SCRIPT_DIR.parent / ".env"
MODEL_PATH = SCRIPT_DIR / "models" / "weather_classifier.pkl"
METADATA_PATH = (
    SCRIPT_DIR / "models" / "weather_classifier_metadata.json"
)

RAW_TABLE = "weather_raw"
ENRICHED_TABLE = "weather_enriched"
OPENAI_MODEL = "gpt-4o-mini"
PAGE_SIZE = 500
UPSERT_BATCH_SIZE = 100
FALLBACK_SUMMARY = "Recommendation unavailable."
PERMANENT_OPENAI_ERROR_CODES = {
    "credit_balance_exhausted",
    "invalid_api_key",
    "organization_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
    "project_spend_limit_exceeded",
}

EXPECTED_FEATURES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]


class UnrecoverableOpenAIError(RuntimeError):
    """Signal a configuration or billing error that retries cannot fix."""


SYSTEM_PROMPT = (
    "You write one-sentence running recommendations for a daily weather app. "
    "You will receive one day's weather, the classifier's good-or-skip "
    "prediction, and its probability of good conditions. Follow the classifier's "
    "prediction and write exactly one sentence that is direct, practical, and "
    "specific to the supplied conditions. Mention uncertainty when the probability "
    "is close to 50 percent. Do not use bullets, headers, or the phrase 'Based on "
    "the data'."
)


# --- Configuration and artifacts ---
def load_configuration(*, require_openai: bool = True) -> dict[str, str]:
    """Load ignored credentials required by the selected execution mode."""
    if ASSIGNMENT_ENV_PATH.is_file():
        load_dotenv(ASSIGNMENT_ENV_PATH)
    load_dotenv(REPOSITORY_ENV_PATH)

    names = ["SUPABASE_URL", "SUPABASE_KEY"]
    if require_openai:
        names.append("OPENAI_API_KEY")
    values = {name: os.getenv(name) for name in names}
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise RuntimeError(
            "Missing required environment variables: "
            f"{', '.join(missing)}. Store them in an ignored .env file."
        )
    return {name: str(value) for name, value in values.items()}


def load_metadata() -> dict[str, Any]:
    """Load and validate the Week 4 model metadata."""
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"Missing model metadata: {METADATA_PATH}")

    try:
        with METADATA_PATH.open("r", encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"Could not load valid JSON metadata from {METADATA_PATH}: {error}"
        ) from error

    features = metadata.get("features")
    if features != EXPECTED_FEATURES:
        raise ValueError(
            "The model metadata has an unexpected feature order. "
            f"Expected {EXPECTED_FEATURES}, received {features}."
        )
    return metadata


def load_classifier(metadata: dict[str, Any]) -> Any:
    """Load the Week 4 classifier and cross-check its input schema."""
    if not MODEL_PATH.is_file() or MODEL_PATH.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty classifier: {MODEL_PATH}")

    try:
        classifier = joblib.load(MODEL_PATH)
    except Exception as error:
        raise RuntimeError(
            "Could not load the saved classifier; verify the Python and "
            f"scikit-learn versions recorded in {METADATA_PATH}: {error}"
        ) from error

    features = metadata["features"]
    model_features = getattr(classifier, "feature_names_in_", None)
    if model_features is not None and list(model_features) != features:
        raise ValueError(
            "The classifier and metadata disagree about feature order: "
            f"{list(model_features)} versus {features}."
        )
    feature_count = getattr(classifier, "n_features_in_", None)
    if feature_count is not None and int(feature_count) != len(features):
        raise ValueError(
            "The classifier and metadata disagree about feature count."
        )
    return classifier


# --- Read and incremental selection ---
def fetch_all_rows(
    supabase: Client,
    table_name: str,
    columns: str = "*",
    page_size: int = PAGE_SIZE,
) -> list[dict[str, Any]]:
    """Fetch every table row using deterministic, inclusive pagination."""
    if page_size < 1:
        raise ValueError("page_size must be at least 1.")

    rows: list[dict[str, Any]] = []
    start = 0
    while True:
        response = (
            supabase.table(table_name)
            .select(columns)
            .order("date")
            .range(start, start + page_size - 1)
            .execute()
        )
        page = response.data
        if page is None:
            raise RuntimeError(f"Supabase returned no data for {table_name}.")
        if not isinstance(page, list):
            raise RuntimeError(
                f"Supabase returned unexpected data for {table_name}."
            )
        if not page:
            break
        rows.extend(page)
        # Advance by the rows actually returned so a project-level response cap
        # smaller than page_size cannot make this stop early.
        start += len(page)
    return rows


def select_unprocessed_rows(
    raw_rows: list[dict[str, Any]],
    enriched_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return raw rows whose dates are absent from weather_enriched."""
    enriched_dates = {
        row.get("date") for row in enriched_rows if row.get("date") is not None
    }
    raw_dates: set[str] = set()
    pending: list[dict[str, Any]] = []

    for row in raw_rows:
        raw_date = row.get("date")
        if not isinstance(raw_date, str) or not raw_date:
            raise ValueError("Every weather_raw row must contain a date string.")
        if raw_date in raw_dates:
            raise ValueError(f"Duplicate date in weather_raw: {raw_date}")
        raw_dates.add(raw_date)
        if raw_date not in enriched_dates:
            pending.append(row)

    return pending


# --- ML transform ---
def build_feature_frame(
    rows: list[dict[str, Any]],
    features: list[str],
) -> pd.DataFrame:
    """Build finite numeric features in the exact metadata column order."""
    if not rows:
        return pd.DataFrame(columns=features, dtype=float)

    missing_by_date: dict[str, list[str]] = {}
    for row in rows:
        missing = [feature for feature in features if feature not in row]
        if missing:
            missing_by_date[str(row.get("date", "unknown"))] = missing
    if missing_by_date:
        raise ValueError(
            f"weather_raw rows are missing model features: {missing_by_date}"
        )

    frame = pd.DataFrame(rows).loc[:, features].copy()
    for feature in features:
        try:
            frame[feature] = pd.to_numeric(frame[feature], errors="raise")
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Feature {feature!r} contains a nonnumeric value."
            ) from error

    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Model features cannot contain null or infinite values.")
    return frame


def classify_rows(
    classifier: Any,
    rows: list[dict[str, Any]],
    features: list[str],
) -> list[dict[str, Any]]:
    """Return date, binary prediction, and probability of positive class 1."""
    if not rows:
        return []

    feature_frame = build_feature_frame(rows, features)
    predictions = np.asarray(classifier.predict(feature_frame))
    probabilities = np.asarray(classifier.predict_proba(feature_frame))
    classes = list(getattr(classifier, "classes_", []))

    if len(classes) != 2 or set(classes) != {0, 1}:
        raise ValueError(
            f"Classifier classes must be exactly [0, 1], received {classes}."
        )
    if predictions.shape != (len(rows),):
        raise ValueError("Classifier returned an unexpected prediction shape.")
    if probabilities.shape != (len(rows), len(classes)):
        raise ValueError("Classifier returned an unexpected probability shape.")
    if not set(predictions.tolist()).issubset({0, 1}):
        raise ValueError("Classifier predictions must contain only 0 and 1.")

    positive_index = classes.index(1)
    good_probabilities = probabilities[:, positive_index]
    if not np.isfinite(good_probabilities).all() or not (
        (good_probabilities >= 0) & (good_probabilities <= 1)
    ).all():
        raise ValueError("Classifier probabilities must be between 0 and 1.")

    return [
        {
            "date": row["date"],
            "good_for_running": bool(predictions[index]),
            "confidence": round(float(good_probabilities[index]), 4),
        }
        for index, row in enumerate(rows)
    ]


def print_prediction_summary(records: list[dict[str, Any]]) -> None:
    """Print the required ML prediction count and confidence range."""
    if not records:
        print("No new predictions were required.")
        return

    good_count = sum(record["good_for_running"] for record in records)
    confidences = [float(record["confidence"]) for record in records]
    print("\n=== ML prediction summary ===")
    print(f"Good-for-running predictions: {good_count} / {len(records)}")
    print(
        "Probability-of-good range: "
        f"{min(confidences):.2%} to {max(confidences):.2%}"
    )


def print_ml_preview(records: list[dict[str, Any]]) -> None:
    """Print five classifier results for the no-write recording preview."""
    print("\n=== ML-only preview (no OpenAI calls or database writes) ===")
    for record in records[:5]:
        print(
            f"  {record['date']} | good={record['good_for_running']} | "
            f"P(good)={float(record['confidence']):.2%}"
        )
    print(
        "Preview complete. Run without --ml-only only when API billing is "
        "available."
    )


# --- LLM transform ---
def make_user_message(
    row: dict[str, Any],
    good_for_running: bool,
    confidence: float,
) -> str:
    """Format one structured, non-conversational enrichment request."""
    prediction = "good for running" if good_for_running else "skip running"
    predicted_class_confidence = (
        confidence if good_for_running else 1.0 - confidence
    )
    return (
        f"Date: {row['date']}\n"
        f"High temperature: {float(row['temperature_2m_max']):.1f}°C\n"
        f"Low temperature: {float(row['temperature_2m_min']):.1f}°C\n"
        f"Precipitation: {float(row['precipitation_sum']):.1f} mm\n"
        f"Maximum wind speed: {float(row['wind_speed_10m_max']):.1f} km/h\n"
        f"ML prediction: {prediction}\n"
        f"Probability of good conditions: {confidence:.0%}\n"
        f"Confidence in the predicted class: {predicted_class_confidence:.0%}"
    )


def validate_summary(text: Any) -> str | None:
    """Return a clean single sentence, or None for invalid LLM output."""
    if not isinstance(text, str) or not text.strip():
        return None

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if any(line.startswith(("-", "*", "#", "•")) for line in lines):
        return None
    cleaned = " ".join(lines)
    if len(cleaned) > 400:
        return None

    without_closing_quote = cleaned.rstrip("\"'”’)]")
    if not without_closing_quote.endswith((".", "!", "?")):
        return None

    # A decimal such as 12.5 has no whitespace after its period, while a new
    # sentence does. Reject a boundary regardless of whether the next sentence
    # begins with uppercase or lowercase text.
    sentence_boundary = re.compile(r"[.!?][\"'”’)]*\s+")
    if sentence_boundary.search(cleaned):
        return None
    return cleaned


def _response_text(response: Any) -> str | None:
    """Defensively extract content from a Chat Completions response."""
    choices = getattr(response, "choices", None)
    if not choices:
        return None
    message = getattr(choices[0], "message", None)
    return getattr(message, "content", None) if message is not None else None


def _api_error_code(error: Exception) -> str | None:
    """Extract a machine-readable code from an OpenAI SDK exception."""
    body = getattr(error, "body", None)
    if not isinstance(body, dict):
        response = getattr(error, "response", None)
        try:
            body = response.json() if response is not None else None
        except (TypeError, ValueError):
            body = None

    if not isinstance(body, dict):
        return None
    details = body.get("error", body)
    if not isinstance(details, dict):
        return None
    code = details.get("code")
    return str(code) if code else None


def generate_summary(
    openai_client: OpenAI,
    row: dict[str, Any],
    record: dict[str, Any],
) -> tuple[str, str | None]:
    """Generate one recommendation, returning a fallback and error if needed."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": make_user_message(
                row,
                bool(record["good_for_running"]),
                float(record["confidence"]),
            ),
        },
    ]
    try:
        response = openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=messages,
            max_tokens=100,
            temperature=0.2,
        )
    except Exception as error:
        error_code = _api_error_code(error)
        if error_code in PERMANENT_OPENAI_ERROR_CODES:
            raise UnrecoverableOpenAIError(
                f"OpenAI request cannot continue: {error_code}."
            ) from error
        message = f"{type(error).__name__}: {error}"
        return FALLBACK_SUMMARY, message[:240]

    summary = validate_summary(_response_text(response))
    if summary is None:
        return FALLBACK_SUMMARY, "The API returned an invalid sentence."
    return summary, None


def enrich_with_llm(
    openai_client: OpenAI,
    rows: list[dict[str, Any]],
    records: list[dict[str, Any]],
) -> int:
    """Attach an LLM summary to every prediction and return failure count."""
    if len(rows) != len(records):
        raise ValueError("Raw rows and ML records must have the same length.")

    failure_count = 0
    for index, (row, record) in enumerate(zip(rows, records), start=1):
        if row["date"] != record["date"]:
            raise ValueError("Raw rows and ML records are out of date order.")

        summary, error = generate_summary(openai_client, row, record)
        record["llm_summary"] = summary
        if error is not None:
            failure_count += 1
            if failure_count <= 3:
                print(f"  LLM fallback for {record['date']}: {error}")

        if index % 50 == 0:
            print(
                f"  Processed {index} / {len(records)} records "
                f"({failure_count} fallbacks)..."
            )

    if records and len(records) % 50:
        print(
            f"  Processed {len(records)} / {len(records)} records "
            f"({failure_count} fallbacks)."
        )
    return failure_count


# --- Load and verify ---
def upsert_in_batches(
    supabase: Client,
    records: list[dict[str, Any]],
    batch_size: int = UPSERT_BATCH_SIZE,
) -> int:
    """Upsert unique enrichment dates in bounded batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if not records:
        return 0

    dates = [record.get("date") for record in records]
    if None in dates or len(dates) != len(set(dates)):
        raise ValueError("Every enrichment record needs one unique date.")
    required = {"date", "good_for_running", "confidence", "llm_summary"}
    if any(not required.issubset(record) for record in records):
        raise ValueError("An enrichment record is missing a required field.")

    total_upserted = 0
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        response = (
            supabase.table(ENRICHED_TABLE)
            .upsert(batch, on_conflict="date", count="exact")
            .execute()
        )
        if response.count is not None:
            confirmed = int(response.count)
        elif response.data is not None:
            confirmed = len(response.data)
        else:
            raise RuntimeError("Supabase did not confirm the upserted rows.")
        if confirmed != len(batch):
            raise RuntimeError(
                f"Expected {len(batch)} upserts but Supabase confirmed {confirmed}."
            )
        total_upserted += confirmed
    return total_upserted


def exact_count(query: Any, label: str) -> int:
    """Execute a Supabase exact-count query and require its count."""
    response = query.execute()
    if response.count is None:
        raise RuntimeError(f"Supabase did not return the exact {label} count.")
    return int(response.count)


def print_verification(supabase: Client) -> None:
    """Print the required total, five samples, and good-day count."""
    total = exact_count(
        supabase.table(ENRICHED_TABLE).select(
            "date", count="exact", head=True
        ),
        "weather_enriched",
    )
    good_count = exact_count(
        supabase.table(ENRICHED_TABLE)
        .select("date", count="exact", head=True)
        .eq("good_for_running", True),
        "good-for-running",
    )
    sample_response = (
        supabase.table(ENRICHED_TABLE)
        .select("date,good_for_running,confidence,llm_summary")
        .order("date")
        .limit(5)
        .execute()
    )
    samples = sample_response.data or []

    print("\n=== weather_enriched verification ===")
    print(f"Total rows: {total}")
    print("Five sample rows:")
    for row in samples:
        confidence = float(row["confidence"])
        print(
            f"  {row['date']} | good={row['good_for_running']} | "
            f"P(good)={confidence:.2%}"
        )
        print(f"    {row['llm_summary']}")
    print(f"Days classified as good for running: {good_count}")


def parse_arguments() -> argparse.Namespace:
    """Parse the optional safe preview used when API billing is unavailable."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ml-only",
        action="store_true",
        help=(
            "read Supabase and run the classifier, but skip OpenAI and all "
            "weather_enriched writes"
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Run incremental read, ML inference, LLM enrichment, load, and checks."""
    arguments = parse_arguments()
    config = load_configuration(require_openai=not arguments.ml_only)
    metadata = load_metadata()
    supabase = create_client(
        config["SUPABASE_URL"],
        config["SUPABASE_KEY"],
    )

    raw_rows = fetch_all_rows(supabase, RAW_TABLE)
    enriched_rows = fetch_all_rows(supabase, ENRICHED_TABLE, "date")
    pending_rows = select_unprocessed_rows(raw_rows, enriched_rows)

    print("=== Incremental processing summary ===")
    print(f"Raw records: {len(raw_rows)}")
    print(f"Already enriched: {len(enriched_rows)}")
    print(f"Records to process this run: {len(pending_rows)}")

    if pending_rows:
        classifier = load_classifier(metadata)
        enrichment_records = classify_rows(
            classifier,
            pending_rows,
            metadata["features"],
        )
        print_prediction_summary(enrichment_records)

        if arguments.ml_only:
            print_ml_preview(enrichment_records)
            return

        # The script applies its own per-record fallback and permanent-error
        # circuit breaker, so SDK-level retries are disabled here.
        openai_client = OpenAI(
            api_key=config["OPENAI_API_KEY"],
            max_retries=0,
        )
        print("\n=== LLM enrichment progress ===")
        try:
            fallback_count = enrich_with_llm(
                openai_client,
                pending_rows,
                enrichment_records,
            )
        except UnrecoverableOpenAIError as error:
            print(f"LLM enrichment stopped safely: {error}")
            print(
                "No weather_enriched rows were written. Use --ml-only for a "
                "read-only preview."
            )
            return
        print(f"LLM fallback summaries: {fallback_count}")

        upserted = upsert_in_batches(supabase, enrichment_records)
        print(f"Upserted {upserted} rows into {ENRICHED_TABLE}.")
    else:
        print("Nothing new to process; skipping model and API calls.")

    print_verification(supabase)


# --- Live LLM summary review ---
# I could not complete a truthful good-versus-weak summary comparison because
# the available OpenAI API organization returned credit_balance_exhausted before
# producing any recommendations. I left the default gpt-4o-mini integration in
# place, but I did not invent examples or write fallback strings to Supabase.
# With API billing available, I would run the default command, compare several
# summaries against all four input features and the stored prediction, and note
# whether any weaker result came from ambiguity near 50% confidence or from the
# prompt giving too little emphasis to an important weather feature.


# --- Ethics and scaling reflection ---
# This classifier was trained on Charlotte, North Carolina weather, and this
# project also uses Charlotte data, so the inference distribution matches the
# training location reasonably well. If the raw table held a different city,
# local climate patterns and the meaning of comfortable running weather could
# shift enough to reduce accuracy, so I would retrain and evaluate on that city.
# The LLM is additive: it receives the stored classifier result and cannot change
# the good_for_running value written by this script. It could still contradict
# that value in prose, which is why the prompt and output spot checks matter.
# At 50,000 rows, sequential-call latency and rate limits would be my largest
# concerns, with API cost and partial failures close behind. I would checkpoint
# incremental batches, add monitored retries, use bounded concurrency within
# rate limits, and consider the OpenAI Batch API for asynchronous enrichment.


if __name__ == "__main__":
    main()
