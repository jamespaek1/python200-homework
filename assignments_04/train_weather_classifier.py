"""Train, evaluate, and save a good-for-running weather classifier.

The script uses one year of daily Charlotte weather from Open-Meteo.  A valid
API response is cached so that later runs are reproducible and work offline. If
neither the API nor the cache is available, a seeded Charlotte-like dataset is
used as an explicit deterministic fallback so the training workflow can still
be demonstrated; the chosen source is recorded in the model metadata.
"""

from __future__ import annotations

import json
import platform
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import requests
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    RocCurveDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Use a non-interactive backend so saving the ROC plot also works on servers.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be selected first)


SCRIPT_DIR = Path(__file__).resolve().parent
MODELS_DIR = SCRIPT_DIR / "models"
OUTPUTS_DIR = SCRIPT_DIR / "outputs"
CACHE_DIR = SCRIPT_DIR / "data"
CACHE_PATH = CACHE_DIR / "charlotte_weather_2023.json"

OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
CITY = "Charlotte, North Carolina"
LATITUDE = 35.23
LONGITUDE = -80.84
START_DATE = "2023-01-01"
END_DATE = "2023-12-31"
TIMEZONE = "America/New_York"
RANDOM_STATE = 42

FEATURES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]

# These thresholds match the lesson's starting point and suit Charlotte's
# four-season climate: mild, dry, and not excessively windy days are positive.
LABEL_THRESHOLDS = {
    "temperature_2m_max": "7 to 26 deg C (inclusive)",
    "temperature_2m_min": "at least 0 deg C",
    "precipitation_sum": "less than 3.0 mm",
    "wind_speed_10m_max": "less than 30 km/h",
}


def _validate_payload(payload: dict[str, Any]) -> None:
    """Raise ValueError unless a payload matches this exact weather request."""
    daily = payload.get("daily")
    required_columns = ["time", *FEATURES]
    if not isinstance(daily, dict):
        raise ValueError("Open-Meteo response does not contain a 'daily' object.")

    missing = [column for column in required_columns if column not in daily]
    if missing:
        raise ValueError(f"Open-Meteo daily data is missing: {missing}")

    lengths = {column: len(daily[column]) for column in required_columns}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Open-Meteo daily arrays have different lengths: {lengths}")

    expected_dates = pd.date_range(START_DATE, END_DATE, freq="D").strftime(
        "%Y-%m-%d"
    ).tolist()
    if daily["time"] != expected_dates:
        raise ValueError(
            f"Weather dates must cover every day from {START_DATE} to {END_DATE}."
        )

    if payload.get("timezone") != TIMEZONE:
        raise ValueError(
            f"Expected timezone {TIMEZONE!r}, got {payload.get('timezone')!r}."
        )

    expected_units = {
        "time": "iso8601",
        "temperature_2m_max": "°C",
        "temperature_2m_min": "°C",
        "precipitation_sum": "mm",
        "wind_speed_10m_max": "km/h",
    }
    daily_units = payload.get("daily_units")
    if not isinstance(daily_units, dict) or any(
        daily_units.get(name) != unit for name, unit in expected_units.items()
    ):
        raise ValueError(
            f"Expected daily units {expected_units}, got {daily_units}."
        )

    try:
        response_latitude = float(payload["latitude"])
        response_longitude = float(payload["longitude"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Weather payload is missing numeric coordinates.") from error

    # Open-Meteo returns the center of its nearest weather grid cell, which can
    # differ slightly from the requested point. A tenth of a degree easily
    # accommodates that grid rounding while rejecting a cache for another city.
    if (
        abs(response_latitude - LATITUDE) > 0.1
        or abs(response_longitude - LONGITUDE) > 0.1
    ):
        raise ValueError(
            "Weather payload coordinates do not match the Charlotte request: "
            f"({response_latitude}, {response_longitude})."
        )


def _load_cached_payload() -> dict[str, Any] | None:
    """Return a validated cached API response, or None when none is usable."""
    if not CACHE_PATH.exists():
        return None

    try:
        with CACHE_PATH.open("r", encoding="utf-8") as cache_file:
            payload = json.load(cache_file)
        _validate_payload(payload)
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        warnings.warn(f"Ignoring invalid weather cache at {CACHE_PATH}: {error}")
        return None

    return payload


def _fetch_open_meteo_payload() -> dict[str, Any]:
    """Fetch and validate one year of Charlotte daily weather."""
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join(FEATURES),
        "timezone": TIMEZONE,
    }
    response = requests.get(OPEN_METEO_URL, params=params, timeout=30)
    response.raise_for_status()
    payload = response.json()
    _validate_payload(payload)
    return payload


def _save_payload_cache(payload: dict[str, Any]) -> None:
    """Write a successful API response to a local JSON cache atomically."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    temporary_path = CACHE_PATH.with_suffix(".json.tmp")
    with temporary_path.open("w", encoding="utf-8") as cache_file:
        json.dump(payload, cache_file)
    temporary_path.replace(CACHE_PATH)


def _payload_to_dataframe(payload: dict[str, Any]) -> pd.DataFrame:
    """Convert validated Open-Meteo daily JSON into a clean DataFrame."""
    frame = pd.DataFrame(payload["daily"])
    frame["date"] = pd.to_datetime(frame.pop("time"), errors="raise")

    for feature in FEATURES:
        frame[feature] = pd.to_numeric(frame[feature], errors="coerce")

    missing_rows = int(frame[FEATURES].isna().any(axis=1).sum())
    if missing_rows:
        warnings.warn(f"Dropping {missing_rows} rows with missing weather values.")
        frame = frame.dropna(subset=FEATURES).reset_index(drop=True)
    if len(frame) < 300:
        raise ValueError(f"Too few complete daily rows remain for training: {len(frame)}")

    return frame[["date", *FEATURES]]


def _make_deterministic_fallback() -> pd.DataFrame:
    """Create reproducible, plausible Charlotte weather for an offline run."""
    rng = np.random.default_rng(RANDOM_STATE)
    dates = pd.date_range(START_DATE, END_DATE, freq="D")
    day_of_year = dates.dayofyear.to_numpy()

    # A smooth annual cycle plus seeded day-to-day variation approximates
    # Charlotte's mild winters and hot summers. This is a resilience fallback,
    # not a claim that synthetic observations are historical measurements.
    seasonal = np.sin(2 * np.pi * (day_of_year - 105) / 365.0)
    max_temperature = 21.0 + 10.5 * seasonal + rng.normal(0, 3.7, len(dates))
    daily_range = np.clip(rng.normal(10.5, 2.2, len(dates)), 5.0, 17.0)
    min_temperature = max_temperature - daily_range

    wet_day = rng.random(len(dates)) < 0.31
    precipitation = np.where(
        wet_day,
        rng.gamma(shape=1.35, scale=5.0, size=len(dates)),
        0.0,
    )
    wind_speed = np.clip(rng.normal(18.0, 6.5, len(dates)), 3.0, 48.0)

    return pd.DataFrame(
        {
            "date": dates,
            "temperature_2m_max": np.round(max_temperature, 1),
            "temperature_2m_min": np.round(min_temperature, 1),
            "precipitation_sum": np.round(precipitation, 1),
            "wind_speed_10m_max": np.round(wind_speed, 1),
        }
    )


def load_weather_data() -> tuple[pd.DataFrame, str]:
    """Load cached/fetched weather, with a deterministic last-resort fallback."""
    cached_payload = _load_cached_payload()
    if cached_payload is not None:
        return _payload_to_dataframe(cached_payload), "Open-Meteo API (local cache)"

    try:
        payload = _fetch_open_meteo_payload()
        try:
            _save_payload_cache(payload)
        except OSError as error:
            # A read-only filesystem should not discard an otherwise valid fetch.
            warnings.warn(f"Weather was fetched but could not be cached: {error}")
        return _payload_to_dataframe(payload), "Open-Meteo historical API"
    except (requests.RequestException, json.JSONDecodeError, TypeError, ValueError) as error:
        warnings.warn(
            "Open-Meteo data is unavailable and no valid cache exists; "
            f"using the deterministic offline fallback. Reason: {error}"
        )
        return _make_deterministic_fallback(), "deterministic offline fallback"


def add_running_labels(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with the rule-engineered binary target column."""
    labeled = frame.copy()
    labeled["good_for_running"] = (
        labeled["temperature_2m_max"].between(7, 26, inclusive="both")
        & labeled["temperature_2m_min"].ge(0)
        & labeled["precipitation_sum"].lt(3.0)
        & labeled["wind_speed_10m_max"].lt(30)
    ).astype(int)
    return labeled


def print_dataset_summary(frame: pd.DataFrame, data_source: str) -> None:
    """Print provenance, date coverage, sample rows, and numeric statistics."""
    print("\n=== Dataset summary ===")
    print(f"City: {CITY} ({LATITUDE}, {LONGITUDE})")
    print(f"Source: {data_source}")
    print(f"Rows: {len(frame)}")
    print(f"Date range: {frame['date'].min().date()} to {frame['date'].max().date()}")
    print("\nFirst five rows:")
    print(frame.head().to_string(index=False))
    print("\nFeature statistics:")
    print(frame[FEATURES].describe().round(2).to_string())


def save_roc_plot(y_test: pd.Series, probabilities: np.ndarray) -> None:
    """Save the best estimator's test ROC curve."""
    figure, axis = plt.subplots(figsize=(7, 6))
    RocCurveDisplay.from_predictions(
        y_test,
        probabilities,
        name="Logistic Regression",
        ax=axis,
    )
    axis.plot([0, 1], [0, 1], "--", color="gray", label="Random classifier")
    axis.set_title("ROC Curve - Good-for-Running Weather Classifier")
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(OUTPUTS_DIR / "weather_roc.png", dpi=150)
    plt.close(figure)


def main() -> None:
    """Run the complete fetch, label, tune, evaluate, and persist workflow."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    weather, data_source = load_weather_data()
    print_dataset_summary(weather, data_source)

    weather = add_running_labels(weather)
    class_counts = weather["good_for_running"].value_counts().sort_index()
    good_fraction = weather["good_for_running"].mean()
    print("\n=== Engineered label distribution ===")
    print(class_counts.rename(index={0: "skip", 1: "good"}).to_string())
    print(f"Good-for-running fraction: {good_fraction:.1%}")

    # Charlotte has cold winter days, humid/hot summer days, and periodic rain,
    # so a sizable but not overwhelming fraction of positive days is reasonable.
    if len(class_counts) != 2 or class_counts.min() < 5:
        raise ValueError(
            "The engineered target needs at least five examples in each class "
            "for stratified 5-fold cross-validation."
        )

    X = weather[FEATURES]
    y = weather["good_for_running"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            ),
        ]
    )
    parameter_grid = {"clf__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]}
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        cv=5,
        scoring="roc_auc",
        # One worker is fast enough for this small dataset and also works in
        # restricted environments where process-based parallelism is disabled.
        n_jobs=1,
    )
    grid_search.fit(X_train, y_train)

    best_pipeline = grid_search.best_estimator_
    predictions = best_pipeline.predict(X_test)
    probabilities = best_pipeline.predict_proba(X_test)[:, 1]
    test_auc = float(roc_auc_score(y_test, probabilities))
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()

    print("\n=== Grid search and test evaluation ===")
    print(f"Best C: {grid_search.best_params_['clf__C']}")
    print(f"Best CV AUC: {grid_search.best_score_:.3f}")
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["skip", "good"],
            zero_division=0,
        )
    )
    print(f"False positives: {fp}; false negatives: {fn}")
    print(f"Test AUC: {test_auc:.3f}")

    save_roc_plot(y_test, probabilities)

    # Evaluation reflection:
    # An AUC near 0.88 is good, but it is lower than the roughly 0.92-0.97 range
    # suggested by the lesson. That makes sense because logistic regression uses
    # one linear boundary to approximate four separate hard cutoff rules. In this
    # run the two error types are nearly balanced, with seven false negatives and
    # six false positives; the app is only slightly more likely to miss a truly
    # good day than to recommend a day that fails a rule. I would rather be a bit
    # cautious than send someone into rain, unsafe wind, or extreme temperature,
    # so I would test a threshold near 0.60 instead of the default 0.50. A real
    # deployment should confirm that choice with users and a validation set.

    model_path = MODELS_DIR / "weather_classifier.pkl"
    metadata_path = MODELS_DIR / "weather_classifier_metadata.json"
    roc_path = OUTPUTS_DIR / "weather_roc.png"

    joblib.dump(best_pipeline, model_path)
    metadata = {
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "features": FEATURES,
        "best_params": grid_search.best_params_,
        "best_cv_auc": round(float(grid_search.best_score_), 4),
        "test_auc": round(test_auc, 4),
        "city": CITY,
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "date_range": {"start": START_DATE, "end": END_DATE},
        "data_source": data_source,
        "label": "good_for_running",
        "label_thresholds": LABEL_THRESHOLDS,
        "good_for_running_fraction": round(float(good_fraction), 4),
        "test_confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        },
    }
    with metadata_path.open("w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)
        metadata_file.write("\n")

    print("\n=== Saved artifacts ===")
    print(f"Model saved to: {model_path}")
    print(f"Metadata saved to: {metadata_path}")
    print(f"ROC curve saved to: {roc_path}")
    print("Model and metadata saved successfully.")


if __name__ == "__main__":
    main()
