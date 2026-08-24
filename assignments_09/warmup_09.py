"""Week 9 warmup: connect to Supabase and practice safe CRUD operations."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from postgrest.exceptions import APIError
from supabase import Client, create_client


SCRIPT_DIR = Path(__file__).resolve().parent
ASSIGNMENT_ENV_PATH = SCRIPT_DIR / ".env"
REPOSITORY_ENV_PATH = SCRIPT_DIR.parent / ".env"


# --- Supabase Connection ---

# Connection Question 1
# supabase-py needs the project's URL and its anon/public API key. Both are in
# the Supabase dashboard under Project Settings -> API. They should be stored in
# an ignored .env file instead of being hardcoded because committed credentials
# can be copied from a public repository and used by someone else.


# Connection Question 2
def get_client() -> Client:
    """Load local credentials and return an authenticated Supabase client."""
    # Prefer the assignment-local file requested by the instructions. The
    # repository-root fallback keeps the script usable during local setup.
    env_path = (
        ASSIGNMENT_ENV_PATH
        if ASSIGNMENT_ENV_PATH.is_file()
        else REPOSITORY_ENV_PATH
    )
    load_dotenv(env_path)

    credentials = {
        "SUPABASE_URL": os.getenv("SUPABASE_URL"),
        "SUPABASE_KEY": os.getenv("SUPABASE_KEY"),
    }
    missing = [name for name, value in credentials.items() if not value]
    if missing:
        missing_names = ", ".join(missing)
        raise RuntimeError(
            f"Missing required environment variables: {missing_names}. "
            f"Add them to {ASSIGNMENT_ENV_PATH}."
        )

    return create_client(
        credentials["SUPABASE_URL"],
        credentials["SUPABASE_KEY"],
    )


# Connection Question 3
# Row Level Security (RLS) is a PostgreSQL feature that applies policies to
# decide which rows each user may read or change. It is disabled here so the
# course's anon client can practice database operations without authentication
# policies. I would keep RLS enabled in a real multi-user application, such as a
# health tracker where users must only be able to access their own records.


# --- supabase-py CRUD ---

# CRUD Question 1
def build_test_record() -> dict[str, Any]:
    """Return one plausible weather record for today's date."""
    return {
        "date": date.today().isoformat(),
        "temperature_2m_max": 24.0,
        "temperature_2m_min": 15.0,
        "precipitation_sum": 0.4,
        "wind_speed_10m_max": 18.0,
    }


def insert_test_record(supabase: Client) -> dict[str, Any]:
    """Insert and return today's non-idempotent test record."""
    response = (
        supabase.table("weather_raw")
        .insert(build_test_record())
        .execute()
    )
    if not response.data:
        raise RuntimeError("Supabase did not return the inserted test record.")

    inserted = response.data[0]
    print(f"Inserted test record for {inserted['date']}.")
    return inserted


# A second insert on the same day attempts to reuse the date primary key, so
# PostgreSQL rejects it with a duplicate-key error. Replacing insert() with
# upsert(record, on_conflict="date") makes the write safe to repeat.


# CRUD Question 2
def get_records_by_date_range(
    supabase: Client,
    start: str,
    end: str,
) -> list[dict[str, Any]]:
    """Return weather rows within an inclusive ISO-formatted date range."""
    start_date = date.fromisoformat(start)
    end_date = date.fromisoformat(end)
    if start_date > end_date:
        raise ValueError("The start date must be on or before the end date.")

    response = (
        supabase.table("weather_raw")
        .select("*")
        .gte("date", start)
        .lte("date", end)
        .order("date")
        .execute()
    )
    return response.data or []


# CRUD Question 3
# insert always tries to create a new row and is useful when a repeated key
# should signal a bug, such as creating a unique user registration. upsert
# creates a missing row or updates the existing row on a chosen conflict key. I
# would use upsert when reloading daily weather because rerunning the pipeline
# should refresh each date instead of failing or creating duplicates.
def safe_upsert(
    supabase: Client,
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Idempotently write weather records using date as the conflict key."""
    if not records:
        print("Upsert skipped: no records were supplied.")
        return []
    if any("date" not in record for record in records):
        raise ValueError("Every upsert record must contain a date.")

    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date", count="exact")
        .execute()
    )
    affected = (
        response.count
        if response.count is not None
        else len(response.data or [])
    )
    print(f"Safely upserted {affected} row(s).")
    return response.data or []


# --- Idempotency ---

# Idempotency Question 1
# Idempotency lets a pipeline be retried after a timeout or crash without
# changing the correct final result. For example, a non-idempotent job might
# insert January through June, crash, and then restart by inserting January
# again. That produces duplicate rows (or a primary-key failure) before the job
# ever reaches July. Upserting by date updates the first half and continues, so
# each day still appears exactly once.


def main() -> None:
    """Run the required insert, range-query, and safe-upsert demonstrations."""
    supabase = get_client()
    today = date.today().isoformat()

    print("=== CRUD Question 1: plain insert ===")
    try:
        insert_test_record(supabase)
    except APIError as error:
        if error.code != "23505":
            raise
        print(
            "Today's test row already exists. This duplicate-key response "
            "demonstrates why plain insert is not idempotent."
        )

    print("\n=== CRUD Question 2: inclusive date-range query ===")
    records = get_records_by_date_range(supabase, today, today)
    print(f"Records from {today} through {today}: {records}")

    print("\n=== CRUD Question 3: safe upsert ===")
    safe_upsert(supabase, [build_test_record()])


if __name__ == "__main__":
    main()
