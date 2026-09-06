# Video link: https://drive.google.com/file/d/1Ylfaw27TojVeSADR_9Pn8meq1m13gVTu/view?usp=sharing
"""Orchestrate the Week 11 weather Extract, Load, Transform, and Load flow."""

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
import requests
from dotenv import load_dotenv
from openai import OpenAI
from prefect import flow, task
from prefect.logging import get_run_logger
from supabase import Client, create_client


SCRIPT_DIR = Path(__file__).resolve().parent
ASSIGNMENT_ENV_PATH = SCRIPT_DIR / ".env"
REPOSITORY_ENV_PATH = SCRIPT_DIR.parent / ".env"
MODEL_PATH = SCRIPT_DIR / "models" / "weather_classifier.pkl"
METADATA_PATH = SCRIPT_DIR / "models" / "weather_classifier_metadata.json"

OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
CITY = "Charlotte, North Carolina"
LATITUDE = 35.23
LONGITUDE = -80.84
TIMEZONE = "America/New_York"
START_DATE = "2023-01-01"
END_DATE = "2023-12-31"
EXPECTED_DAY_COUNT = 365

RAW_TABLE = "weather_raw"
ENRICHED_TABLE = "weather_enriched"
OPENAI_MODEL = "gpt-4o-mini"
PAGE_SIZE = 500
UPSERT_BATCH_SIZE = 100
FALLBACK_SUMMARY = "Recommendation unavailable."
OFFLINE_FALLBACK_SUMMARY = (
    "Recommendation unavailable because this was an offline demonstration."
)

EXPECTED_FEATURES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]

PERMANENT_OPENAI_ERROR_CODES = {
    "credit_balance_exhausted",
    "insufficient_quota",
    "invalid_api_key",
    "organization_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
    "project_spend_limit_exceeded",
}

SYSTEM_PROMPT = (
    "You write one-sentence running recommendations for a daily weather app. "
    "You receive one day's weather, a classifier prediction, and the "
    "probability of good conditions. Follow the classifier's prediction and "
    "write exactly one direct, practical sentence grounded in the supplied "
    "temperatures, precipitation, wind, and probability. Mention uncertainty "
    "when the probability is close to 50 percent. Do not use bullets, headers, "
    "or the phrase 'Based on the data'."
)


# --- Shared configuration and validation helpers ---
def _load_environment() -> None:
    """Load ignored assignment or repository credentials without exposing them."""
    if ASSIGNMENT_ENV_PATH.is_file():
        load_dotenv(ASSIGNMENT_ENV_PATH)
    load_dotenv(REPOSITORY_ENV_PATH)


def _required_environment(names: tuple[str, ...]) -> dict[str, str]:
    """Return required environment values or raise a useful configuration error."""
    _load_environment()
    values = {name: os.getenv(name) for name in names}
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise RuntimeError(
            "Missing required environment variables: "
            f"{', '.join(missing)}. Store them in an ignored .env file."
        )
    return {name: str(value) for name, value in values.items()}


def get_supabase_client() -> Client:
    """Create a Supabase client inside the task that uses it."""
    config = _required_environment(("SUPABASE_URL", "SUPABASE_KEY"))
    return create_client(config["SUPABASE_URL"], config["SUPABASE_KEY"])


def get_openai_client() -> OpenAI:
    """Create a fail-fast client; this pipeline handles each error explicitly."""
    config = _required_environment(("OPENAI_API_KEY",))
    return OpenAI(
        api_key=config["OPENAI_API_KEY"],
        max_retries=0,
        timeout=30.0,
    )


def _reshape_weather_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate Open-Meteo daily arrays and return one dictionary per date."""
    daily = payload.get("daily")
    if not isinstance(daily, dict):
        raise ValueError("Open-Meteo response is missing the daily object.")

    required_fields = ["time", *EXPECTED_FEATURES]
    missing = [field for field in required_fields if field not in daily]
    if missing:
        raise ValueError(
            "Open-Meteo daily data is missing fields: " f"{', '.join(missing)}."
        )

    if any(not isinstance(daily[field], list) for field in required_fields):
        raise ValueError("Open-Meteo daily fields must all be lists.")
    lengths = {field: len(daily[field]) for field in required_fields}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Open-Meteo daily arrays have different lengths: {lengths}")
    if lengths["time"] != EXPECTED_DAY_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_DAY_COUNT} daily records, received "
            f"{lengths['time']}."
        )
    if daily["time"][0] != START_DATE or daily["time"][-1] != END_DATE:
        raise ValueError("Open-Meteo returned unexpected 2023 date boundaries.")

    return [
        {
            "date": daily["time"][index],
            **{
                feature: daily[feature][index]
                for feature in EXPECTED_FEATURES
            },
        }
        for index in range(EXPECTED_DAY_COUNT)
    ]


def _load_metadata() -> dict[str, Any]:
    """Load model metadata and require the expected ordered feature schema."""
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"Missing model metadata: {METADATA_PATH}")
    try:
        with METADATA_PATH.open("r", encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read valid model metadata: {error}") from error

    if metadata.get("features") != EXPECTED_FEATURES:
        raise ValueError(
            "Model metadata feature order does not match the pipeline schema."
        )
    return metadata


def _load_classifier(metadata: dict[str, Any]) -> Any:
    """Load the saved sklearn Pipeline and cross-check its feature schema."""
    if not MODEL_PATH.is_file() or MODEL_PATH.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty classifier: {MODEL_PATH}")
    try:
        classifier = joblib.load(MODEL_PATH)
    except Exception as error:
        raise RuntimeError(f"Could not load the saved classifier: {error}") from error

    features = metadata["features"]
    model_features = getattr(classifier, "feature_names_in_", None)
    if model_features is not None and list(model_features) != features:
        raise ValueError("Classifier and metadata feature names disagree.")
    feature_count = getattr(classifier, "n_features_in_", None)
    if feature_count is not None and int(feature_count) != len(features):
        raise ValueError("Classifier and metadata feature counts disagree.")
    return classifier


def _build_feature_frame(
    records: list[dict[str, Any]],
    features: list[str],
) -> pd.DataFrame:
    """Build finite numeric model inputs in metadata order."""
    if not records:
        return pd.DataFrame(columns=features, dtype=float)

    missing_by_date: dict[str, list[str]] = {}
    for record in records:
        missing = [feature for feature in features if feature not in record]
        if missing:
            missing_by_date[str(record.get("date", "unknown"))] = missing
    if missing_by_date:
        raise ValueError(f"Raw records are missing features: {missing_by_date}")

    frame = pd.DataFrame(records).loc[:, features].copy()
    for feature in features:
        try:
            frame[feature] = pd.to_numeric(frame[feature], errors="raise")
        except (TypeError, ValueError) as error:
            raise ValueError(f"Feature {feature!r} is not numeric.") from error
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Model features cannot contain null or infinite values.")
    return frame


def _fetch_all_enriched_rows(
    supabase: Client,
    page_size: int = PAGE_SIZE,
) -> list[dict[str, Any]]:
    """Fetch all enriched dates and summaries using stable pagination."""
    if page_size < 1:
        raise ValueError("page_size must be at least 1.")

    rows: list[dict[str, Any]] = []
    start = 0
    while True:
        response = (
            supabase.table(ENRICHED_TABLE)
            .select("date,llm_summary")
            .order("date")
            .range(start, start + page_size - 1)
            .execute()
        )
        page = response.data
        if page is None or not isinstance(page, list):
            raise RuntimeError("Supabase returned invalid weather_enriched data.")
        if not page:
            break
        rows.extend(page)
        start += len(page)
    return rows


def _is_fallback_summary(value: Any) -> bool:
    """Return whether a saved summary should be eligible for explicit repair."""
    return value in {FALLBACK_SUMMARY, OFFLINE_FALLBACK_SUMMARY, None, ""}


def _select_pending_records(
    raw_records: list[dict[str, Any]],
    enriched_rows: list[dict[str, Any]],
    reprocess_fallbacks: bool,
) -> list[dict[str, Any]]:
    """Apply the incremental date check, optionally repairing fallback rows."""
    completed_dates = {
        row.get("date")
        for row in enriched_rows
        if row.get("date")
        and (
            not reprocess_fallbacks
            or not _is_fallback_summary(row.get("llm_summary"))
        )
    }

    seen_dates: set[str] = set()
    pending: list[dict[str, Any]] = []
    for record in raw_records:
        record_date = record.get("date")
        if not isinstance(record_date, str) or not record_date:
            raise ValueError("Every raw record must have a nonempty date string.")
        if record_date in seen_dates:
            raise ValueError(f"Duplicate raw date: {record_date}")
        seen_dates.add(record_date)
        if record_date not in completed_dates:
            pending.append(record)
    return pending


def _classify_records(
    classifier: Any,
    records: list[dict[str, Any]],
    features: list[str],
) -> list[dict[str, Any]]:
    """Run batch predict and predict_proba, storing probability of class 1."""
    if not records:
        return []

    frame = _build_feature_frame(records, features)
    predictions = np.asarray(classifier.predict(frame))
    probabilities = np.asarray(classifier.predict_proba(frame))
    classes = list(getattr(classifier, "classes_", []))

    if len(classes) != 2 or set(classes) != {0, 1}:
        raise ValueError(f"Classifier classes must be 0 and 1, received {classes}.")
    if predictions.shape != (len(records),):
        raise ValueError("Classifier returned an unexpected prediction shape.")
    if probabilities.shape != (len(records), len(classes)):
        raise ValueError("Classifier returned an unexpected probability shape.")
    if not set(predictions.tolist()).issubset({0, 1}):
        raise ValueError("Classifier predictions must contain only 0 and 1.")

    positive_probabilities = probabilities[:, classes.index(1)]
    if not np.isfinite(positive_probabilities).all() or not (
        (positive_probabilities >= 0) & (positive_probabilities <= 1)
    ).all():
        raise ValueError("Classifier probabilities must be between 0 and 1.")

    return [
        {
            "date": record["date"],
            "good_for_running": bool(predictions[index]),
            "confidence": round(float(positive_probabilities[index]), 4),
        }
        for index, record in enumerate(records)
    ]


def _make_user_message(
    raw_record: dict[str, Any],
    enrichment_record: dict[str, Any],
) -> str:
    """Build one structured, non-conversational LLM request."""
    is_good = bool(enrichment_record["good_for_running"])
    probability_good = float(enrichment_record["confidence"])
    prediction = "good for running" if is_good else "skip running"
    predicted_class_confidence = (
        probability_good if is_good else 1.0 - probability_good
    )
    return (
        f"Date: {raw_record['date']}\n"
        f"High temperature: {float(raw_record['temperature_2m_max']):.1f}°C\n"
        f"Low temperature: {float(raw_record['temperature_2m_min']):.1f}°C\n"
        f"Precipitation: {float(raw_record['precipitation_sum']):.1f} mm\n"
        f"Maximum wind speed: "
        f"{float(raw_record['wind_speed_10m_max']):.1f} km/h\n"
        f"ML prediction: {prediction}\n"
        f"Probability of good conditions: {probability_good:.0%}\n"
        f"Confidence in predicted class: {predicted_class_confidence:.0%}"
    )


def _validate_one_sentence(value: Any) -> str | None:
    """Return cleaned one-sentence output or None for malformed text."""
    if not isinstance(value, str) or not value.strip():
        return None
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    if any(line.startswith(("-", "*", "#", "•")) for line in lines):
        return None
    cleaned = " ".join(lines)
    if len(cleaned) > 400:
        return None
    if not cleaned.rstrip("\"'”’)]").endswith((".", "!", "?")):
        return None
    if re.search(r"[.!?][\"'”’)]*\s+", cleaned):
        return None
    return cleaned


def _generate_summary(
    openai_client: OpenAI,
    raw_record: dict[str, Any],
    enrichment_record: dict[str, Any],
) -> str:
    """Call gpt-4o-mini and require a nonempty one-sentence response."""
    response = openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _make_user_message(raw_record, enrichment_record),
            },
        ],
        max_tokens=100,
        temperature=0.2,
    )
    choices = getattr(response, "choices", None)
    message = getattr(choices[0], "message", None) if choices else None
    summary = _validate_one_sentence(getattr(message, "content", None))
    if summary is None:
        raise ValueError("OpenAI returned an invalid one-sentence recommendation.")
    return summary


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


def _confirmed_upsert_count(response: Any, expected: int) -> int:
    """Require Supabase to confirm every record in an upsert batch."""
    if response.count is not None:
        confirmed = int(response.count)
    elif response.data is not None:
        confirmed = len(response.data)
    else:
        raise RuntimeError("Supabase did not confirm the upserted rows.")
    if confirmed != expected:
        raise RuntimeError(
            f"Expected {expected} upserts but Supabase confirmed {confirmed}."
        )
    return confirmed


def _upsert_batches(
    supabase: Client,
    table_name: str,
    records: list[dict[str, Any]],
    required_keys: set[str],
    batch_size: int = UPSERT_BATCH_SIZE,
) -> int:
    """Validate and idempotently upsert records in bounded batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if not records:
        return 0

    dates = [record.get("date") for record in records]
    if None in dates or len(dates) != len(set(dates)):
        raise ValueError("Every upsert record needs one unique date.")
    if any(not required_keys.issubset(record) for record in records):
        raise ValueError(f"A {table_name} record is missing a required field.")

    total = 0
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        response = (
            supabase.table(table_name)
            .upsert(batch, on_conflict="date", count="exact")
            .execute()
        )
        total += _confirmed_upsert_count(response, len(batch))
    return total


# --- Task 1: Extract ---
@task(retries=2, retry_delay_seconds=10)
def extract() -> list[dict[str, Any]]:
    """Fetch and reshape all 2023 daily Charlotte weather records."""
    logger = get_run_logger()
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join(EXPECTED_FEATURES),
        "timezone": TIMEZONE,
    }
    response = requests.get(
        OPEN_METEO_URL,
        params=params,
        timeout=30,
        headers={"User-Agent": "python200-week11-capstone/1.0"},
    )
    response.raise_for_status()
    records = _reshape_weather_payload(response.json())
    print(f"Extracted {len(records)} daily records for {CITY}.")
    logger.info("Open-Meteo extraction returned %d records.", len(records))
    return records


# --- Task 2: Load raw ---
@task(retries=2, retry_delay_seconds=5)
def load_raw(raw_records: list[dict[str, Any]]) -> int:
    """Upsert raw weather rows by date and return the confirmed count."""
    logger = get_run_logger()
    required = {"date", *EXPECTED_FEATURES}
    count = _upsert_batches(
        get_supabase_client(),
        RAW_TABLE,
        raw_records,
        required,
    )
    print(f"Upserted {count} rows into {RAW_TABLE}.")
    logger.info("Raw load confirmed %d upserts.", count)
    return count


# --- Task 3: Transform with ML and LLM ---
@task
def transform(
    raw_records: list[dict[str, Any]],
    offline_demo: bool = False,
    reprocess_fallbacks: bool = False,
) -> list[dict[str, Any]]:
    """Incrementally classify records and attach one recommendation to each."""
    logger = get_run_logger()
    enriched_rows = _fetch_all_enriched_rows(get_supabase_client())
    effective_reprocess_fallbacks = reprocess_fallbacks or not offline_demo
    pending_records = _select_pending_records(
        raw_records,
        enriched_rows,
        effective_reprocess_fallbacks,
    )
    skipped_count = len(raw_records) - len(pending_records)
    print(
        f"Records to transform: {len(pending_records)} "
        f"(skipping {skipped_count} already enriched)."
    )
    logger.info(
        "Incremental check selected %d records and skipped %d.",
        len(pending_records),
        skipped_count,
    )
    if not pending_records:
        print("All extracted records are already enriched.")
        return []

    metadata = _load_metadata()
    classifier = _load_classifier(metadata)
    enrichment_records = _classify_records(
        classifier,
        pending_records,
        metadata["features"],
    )
    good_count = sum(record["good_for_running"] for record in enrichment_records)
    print(
        f"ML classification complete: {good_count} / "
        f"{len(enrichment_records)} good-running predictions."
    )

    openai_client: OpenAI | None = None
    permanent_error_code: str | None = None
    fallback_count = 0
    if offline_demo:
        logger.warning(
            "Offline demo is active: no OpenAI calls will be made, and all "
            "summaries will be labeled fallback text."
        )
    else:
        openai_client = get_openai_client()

    for index, (raw_record, enrichment_record) in enumerate(
        zip(pending_records, enrichment_records),
        start=1,
    ):
        if offline_demo:
            summary = OFFLINE_FALLBACK_SUMMARY
            fallback_count += 1
        elif permanent_error_code is not None:
            summary = FALLBACK_SUMMARY
            fallback_count += 1
        else:
            try:
                if openai_client is None:
                    raise RuntimeError("OpenAI client was not initialized.")
                summary = _generate_summary(
                    openai_client,
                    raw_record,
                    enrichment_record,
                )
            except Exception as error:
                summary = FALLBACK_SUMMARY
                fallback_count += 1
                error_code = _api_error_code(error)
                logger.warning(
                    "LLM fallback for %s after %s (status=%s, code=%s).",
                    enrichment_record["date"],
                    type(error).__name__,
                    getattr(error, "status_code", "unknown"),
                    error_code or "unknown",
                )
                if error_code in PERMANENT_OPENAI_ERROR_CODES:
                    permanent_error_code = error_code
                    logger.warning(
                        "Disabling remaining OpenAI calls after permanent "
                        "error code %s.",
                        error_code,
                    )

        enrichment_record["llm_summary"] = summary
        if index % 50 == 0:
            print(
                f"LLM stage processed {index} / {len(enrichment_records)} "
                f"records ({fallback_count} fallbacks)."
            )

    if len(enrichment_records) % 50:
        print(
            f"LLM stage processed {len(enrichment_records)} / "
            f"{len(enrichment_records)} records ({fallback_count} fallbacks)."
        )
    print(
        f"Transform complete: {len(enrichment_records)} records "
        f"({fallback_count} fallbacks)."
    )
    return enrichment_records


# --- Task 4: Load enriched ---
@task(retries=2, retry_delay_seconds=5)
def load_enriched(enrichment_records: list[dict[str, Any]]) -> int:
    """Upsert enrichment rows or return cleanly when there is nothing to load."""
    logger = get_run_logger()
    if not enrichment_records:
        print("No new enrichment records to load.")
        logger.info("Enriched load skipped because the record list was empty.")
        return 0

    required = {"date", "good_for_running", "confidence", "llm_summary"}
    count = _upsert_batches(
        get_supabase_client(),
        ENRICHED_TABLE,
        enrichment_records,
        required,
    )
    print(f"Upserted {count} rows into {ENRICHED_TABLE}.")
    logger.info("Enriched load confirmed %d upserts.", count)
    return count


# --- Orchestration flow ---
@flow(log_prints=True)
def etl_pipeline(
    offline_demo: bool = False,
    reprocess_fallbacks: bool = False,
) -> dict[str, int | str]:
    """Run Extract -> Load raw -> Transform -> Load enriched in order."""
    raw_records = extract()
    raw_upserts = load_raw(raw_records)
    enrichment_records = transform(
        raw_records,
        offline_demo=offline_demo,
        reprocess_fallbacks=reprocess_fallbacks,
    )
    enriched_upserts = load_enriched(enrichment_records)
    mode = "offline fallback demo" if offline_demo else "OpenAI-enabled"
    print(f"Pipeline complete in {mode} mode.")
    return {
        "mode": mode,
        "raw_records": len(raw_records),
        "raw_upserts": raw_upserts,
        "enrichment_records": len(enrichment_records),
        "enriched_upserts": enriched_upserts,
    }


def parse_arguments() -> argparse.Namespace:
    """Parse explicit demo and repair modes for local execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline-demo",
        action="store_true",
        help=(
            "run all four tasks without OpenAI and write clearly labeled "
            "fallback summaries"
        ),
    )
    parser.add_argument(
        "--reprocess-fallbacks",
        action="store_true",
        help="reprocess existing rows whose summaries are fallback values",
    )
    return parser.parse_args()


def main() -> None:
    """Run the Prefect flow from command-line options."""
    arguments = parse_arguments()
    etl_pipeline(
        offline_demo=arguments.offline_demo,
        reprocess_fallbacks=arguments.reprocess_fallbacks,
    )


if __name__ == "__main__":
    main()
