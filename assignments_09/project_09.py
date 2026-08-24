# Video link: https://drive.google.com/file/d/1p9bPhUXH79AOUC2GL4fcUTzYcWEJOm9R/view?usp=sharing
"""Extract 2023 Charlotte weather and idempotently load it into Supabase."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from supabase import Client, create_client


SCRIPT_DIR = Path(__file__).resolve().parent
ASSIGNMENT_ENV_PATH = SCRIPT_DIR / ".env"
REPOSITORY_ENV_PATH = SCRIPT_DIR.parent / ".env"

OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
CITY = "Charlotte, North Carolina"
LATITUDE = 35.23
LONGITUDE = -80.84
TIMEZONE = "America/New_York"
START_DATE = "2023-01-01"
END_DATE = "2023-12-31"
SPOT_CHECK_DATE = "2023-07-04"

DAILY_FIELDS = (
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
)


def get_client() -> Client:
    """Create a Supabase client from ignored environment variables."""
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
        raise RuntimeError(
            "Missing required environment variables: "
            f"{', '.join(missing)}. Add them to {ASSIGNMENT_ENV_PATH}."
        )

    return create_client(
        credentials["SUPABASE_URL"],
        credentials["SUPABASE_KEY"],
    )


# --- Extract ---
def extract_weather() -> dict[str, Any]:
    """Fetch the full 2023 daily weather response from Open-Meteo."""
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join(DAILY_FIELDS),
        "timezone": TIMEZONE,
    }
    response = requests.get(OPEN_METEO_URL, params=params, timeout=30)
    response.raise_for_status()
    payload = response.json()

    daily = payload.get("daily")
    returned_days = (
        len(daily.get("time", [])) if isinstance(daily, dict) else 0
    )
    print("=== Extract response summary ===")
    print(f"HTTP status: {response.status_code}")
    print(f"City: {CITY} ({LATITUDE}, {LONGITUDE})")
    print(f"Returned timezone: {payload.get('timezone')}")
    print(f"Returned daily records: {returned_days}")
    print(f"Daily units: {payload.get('daily_units')}")
    return payload


# --- Transform ---
def transform_weather(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert Open-Meteo's parallel daily arrays into database rows."""
    daily = payload.get("daily")
    if not isinstance(daily, dict):
        raise ValueError("Open-Meteo response is missing the 'daily' object.")

    required_fields = ("time", *DAILY_FIELDS)
    missing = [field for field in required_fields if field not in daily]
    if missing:
        raise ValueError(
            "Open-Meteo daily data is missing fields: "
            f"{', '.join(missing)}."
        )

    try:
        lengths = {field: len(daily[field]) for field in required_fields}
    except TypeError as error:
        raise ValueError("Open-Meteo daily fields must be arrays.") from error
    if len(set(lengths.values())) != 1:
        raise ValueError(
            f"Open-Meteo daily arrays have different lengths: {lengths}"
        )

    records = [
        {
            "date": daily["time"][index],
            **{
                field: daily[field][index]
                for field in DAILY_FIELDS
            },
        }
        for index in range(lengths["time"])
    ]
    if not records:
        raise ValueError("Open-Meteo returned no daily weather records.")

    print("\n=== Transform summary ===")
    print(f"Prepared {len(records)} row dictionaries.")
    print(f"First record: {records[0]}")
    print(f"Last record:  {records[-1]}")
    return records


# A non-leap full year should contain 365 daily records. The live 2023 run for
# this submission returned 365. A different result could mean missing source
# readings, an incomplete date range, a leap year, or an API response problem.


def count_rows(
    supabase: Client,
    start: str | None = None,
    end: str | None = None,
) -> int:
    """Return an exact table count, optionally within an inclusive date range."""
    query = supabase.table("weather_raw").select("date", count="exact")
    if start is not None:
        query = query.gte("date", start)
    if end is not None:
        query = query.lte("date", end)
    response = query.execute()
    if response.count is None:
        raise RuntimeError("Supabase did not return the requested exact count.")
    return response.count


# --- Load ---
def load_weather(
    supabase: Client,
    records: list[dict[str, Any]],
) -> int:
    """Upsert all weather rows using date as the unique conflict key."""
    if not records:
        raise ValueError("Cannot load an empty weather record list.")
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
    print(f"Upserted {affected} rows into weather_raw.")
    return affected


def _first_row(response: Any) -> dict[str, Any] | None:
    """Return the first Supabase result row, if one exists."""
    return response.data[0] if response.data else None


def find_nearest_record(
    supabase: Client,
    target_date: str,
) -> tuple[dict[str, Any] | None, bool]:
    """Return the target row or the closest available row by calendar date."""
    exact_response = (
        supabase.table("weather_raw")
        .select("*")
        .eq("date", target_date)
        .limit(1)
        .execute()
    )
    exact = _first_row(exact_response)
    if exact is not None:
        return exact, True

    previous_response = (
        supabase.table("weather_raw")
        .select("*")
        .lte("date", target_date)
        .order("date", desc=True)
        .limit(1)
        .execute()
    )
    next_response = (
        supabase.table("weather_raw")
        .select("*")
        .gte("date", target_date)
        .order("date")
        .limit(1)
        .execute()
    )
    candidates = [
        row
        for row in (
            _first_row(previous_response),
            _first_row(next_response),
        )
        if row is not None
    ]
    if not candidates:
        return None, False

    target = date.fromisoformat(target_date)
    nearest = min(
        candidates,
        key=lambda row: abs(date.fromisoformat(row["date"]) - target),
    )
    return nearest, False


# --- Verify ---
def verify_load(supabase: Client) -> None:
    """Print the required total, date bounds, and July 4 spot check."""
    total_rows = count_rows(supabase)
    earliest_response = (
        supabase.table("weather_raw")
        .select("date")
        .order("date")
        .limit(1)
        .execute()
    )
    latest_response = (
        supabase.table("weather_raw")
        .select("date")
        .order("date", desc=True)
        .limit(1)
        .execute()
    )
    earliest = _first_row(earliest_response)
    latest = _first_row(latest_response)
    spot_check, exact_match = find_nearest_record(
        supabase,
        SPOT_CHECK_DATE,
    )

    print("\n=== Supabase verification ===")
    print(f"Total rows in weather_raw: {total_rows}")
    print(f"Earliest date: {earliest['date'] if earliest else 'table is empty'}")
    print(f"Latest date:   {latest['date'] if latest else 'table is empty'}")
    if spot_check is None:
        print("July 4 spot check: table is empty")
    elif exact_match:
        print(f"Row for {SPOT_CHECK_DATE}: {spot_check}")
    else:
        print(
            f"No row exists for {SPOT_CHECK_DATE}; nearest row: {spot_check}"
        )


def main() -> None:
    """Run the complete Extract + Load pipeline and verify its result."""
    supabase = get_client()
    payload = extract_weather()
    records = transform_weather(payload)

    year_count_before = count_rows(supabase, START_DATE, END_DATE)
    print(f"\n2023 rows before upsert: {year_count_before}")
    load_weather(supabase, records)
    year_count_after = count_rows(supabase, START_DATE, END_DATE)
    print(f"2023 rows after upsert:  {year_count_after}")
    verify_load(supabase)


# On the second live run, the 2023 row count was 365 before and 365 after the
# upsert. This unchanged count shows the load is idempotent: matching dates are
# updated rather than duplicated. The separate warmup row for today's date can
# make the full weather_raw table contain 366 rows without breaking idempotency.


if __name__ == "__main__":
    main()
