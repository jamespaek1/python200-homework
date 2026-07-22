"""Load the saved weather classifier and predict hypothetical running days.

Run ``train_weather_classifier.py`` before running this script.  The fitted
Pipeline handles scaling, so the hypothetical days below contain raw weather
measurements in the same feature order used during training.
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = SCRIPT_DIR / "models" / "weather_classifier.pkl"
METADATA_PATH = SCRIPT_DIR / "models" / "weather_classifier_metadata.json"

# These are the four raw Open-Meteo measurements required by the assignment.
# Their order matters because the saved scaler and classifier were fitted in
# this order.
EXPECTED_RAW_FEATURES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]

FEATURE_UNITS = {
    "temperature_2m_max": "°C",
    "temperature_2m_min": "°C",
    "precipitation_sum": "mm",
    "wind_speed_10m_max": "km/h",
}


def load_artifacts():
    """Load the trained Pipeline and its metadata with helpful failures."""
    missing_paths = [
        path for path in (MODEL_PATH, METADATA_PATH) if not path.is_file()
    ]
    if missing_paths:
        missing = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(
            f"Missing trained artifact(s): {missing}. "
            "Run train_weather_classifier.py first to create the model and "
            "metadata files."
        )

    try:
        with METADATA_PATH.open("r", encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"Could not read valid metadata from {METADATA_PATH}: {error}"
        ) from error

    try:
        classifier = joblib.load(MODEL_PATH)
    except Exception as error:
        raise RuntimeError(
            f"Could not load the model from {MODEL_PATH}. The file may be "
            "damaged or was created with incompatible Python/scikit-learn "
            f"versions: {error}"
        ) from error

    return classifier, metadata


def validate_artifact_features(classifier, metadata):
    """Return and cross-check the raw feature names expected for inference."""
    features = metadata.get("features")
    if not isinstance(features, list) or not all(
        isinstance(feature, str) for feature in features
    ):
        raise ValueError(
            "Metadata must contain a 'features' list of ordered feature names. "
            "Re-run train_weather_classifier.py to recreate the artifacts."
        )

    if features != EXPECTED_RAW_FEATURES:
        raise ValueError(
            "The metadata's raw feature order is not the expected order. "
            f"Expected {EXPECTED_RAW_FEATURES}, but found {features}."
        )

    model_features = getattr(classifier, "feature_names_in_", None)
    if model_features is not None and list(model_features) != features:
        raise ValueError(
            "The model and metadata disagree about feature order. "
            f"Model: {list(model_features)}; metadata: {features}. "
            "Re-run the training script so the artifacts match."
        )

    model_feature_count = getattr(classifier, "n_features_in_", None)
    if model_feature_count is not None and model_feature_count != len(features):
        raise ValueError(
            "The model and metadata disagree about the number of features. "
            f"Model: {model_feature_count}; metadata: {len(features)}."
        )

    return features


def print_metadata(metadata, features):
    """Print the key training context required by the assignment."""
    if "city" not in metadata or "test_auc" not in metadata:
        raise ValueError(
            "Metadata is missing the required 'city' or 'test_auc' value. "
            "Re-run train_weather_classifier.py to recreate it."
        )

    city = metadata["city"]
    if isinstance(city, dict):
        city_name = city.get("name", "Unnamed location")
        latitude = city.get("latitude", "unknown")
        longitude = city.get("longitude", "unknown")
        city_text = f"{city_name} (latitude {latitude}, longitude {longitude})"
    else:
        city_text = str(city)
        if "latitude" in metadata and "longitude" in metadata:
            city_text += (
                f" (latitude {metadata['latitude']}, "
                f"longitude {metadata['longitude']})"
            )

    try:
        auc_text = f"{float(metadata['test_auc']):.3f}"
    except (TypeError, ValueError):
        auc_text = str(metadata["test_auc"])

    print("Weather classifier metadata")
    print(f"  City: {city_text}")
    print(f"  Features (in order): {', '.join(features)}")
    print(f"  Test AUC: {auc_text}")


def build_hypothetical_days(features):
    """Create varied raw weather cases in the exact metadata feature order."""
    case_names = [
        "Clear, mild day",
        "Cool but comfortable day",
        "Borderline warm, wet, and windy day",
        "Cold day below freezing",
        "Hot, stormy day",
        "Mild but rainy day",
    ]
    raw_values = [
        [22.0, 13.0, 0.0, 12.0],
        [12.0, 4.0, 0.4, 18.0],
        [25.8, 8.0, 2.9, 29.5],
        [3.0, -4.0, 0.0, 8.0],
        [33.0, 22.0, 14.0, 46.0],
        [19.0, 10.0, 10.0, 16.0],
    ]

    days = pd.DataFrame(raw_values, columns=features)
    validate_input_feature_order(days, features)
    return case_names, days


def validate_input_feature_order(days, expected_features):
    """Reject missing, extra, or reordered raw input columns."""
    actual_features = list(days.columns)
    if actual_features != expected_features:
        raise ValueError(
            "Prediction input columns must exactly match metadata order. "
            f"Expected {expected_features}, but received {actual_features}."
        )


def probability_of_good_class(classifier, days):
    """Return probabilities for class 1 rather than assuming a column index."""
    if not hasattr(classifier, "predict_proba"):
        raise ValueError(
            "The saved classifier does not provide predict_proba(), so it "
            "cannot report the required probability."
        )

    classes = list(getattr(classifier, "classes_", []))
    if 1 not in classes:
        raise ValueError(
            f"The saved classifier has classes {classes}, but positive class 1 "
            "('good for running') is required."
        )

    good_class_index = classes.index(1)
    return classifier.predict_proba(days)[:, good_class_index]


def print_predictions(classifier, case_names, days):
    """Print inputs, predicted class, and probability for every case."""
    predictions = classifier.predict(days)
    good_probabilities = probability_of_good_class(classifier, days)

    print("\nPredictions for hypothetical days")
    for day_number, (case_name, (_, row), prediction, probability) in enumerate(
        zip(case_names, days.iterrows(), predictions, good_probabilities),
        start=1,
    ):
        predicted_label = "GOOD for running" if prediction == 1 else "SKIP running"
        print(f"\nDay {day_number}: {case_name}")
        for feature, value in row.items():
            print(f"  {feature}: {value:.1f} {FEATURE_UNITS[feature]}")
        print(f"  Predicted class: {predicted_label} ({int(prediction)})")
        print(f"  Probability of good for running: {probability:.1%}")


def main():
    """Load artifacts, validate their schema, and make predictions."""
    try:
        classifier, metadata = load_artifacts()
        features = validate_artifact_features(classifier, metadata)
        print_metadata(metadata, features)
        case_names, days = build_hypothetical_days(features)
        print_predictions(classifier, case_names, days)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"Prediction failed: {error}", file=sys.stderr)
        return 1

    return 0


# --- Reflection ---
# The warm, wet, and windy borderline case receives a 10.1% probability of being
# good for running with the saved model, so its "skip" answer is confident even
# though three inputs are just inside their hand-written positive thresholds. A
# probability of 0.52 would be uncertain: I would show the probability to the
# runner or ask about their risk preference instead of presenting it as a firm
# recommendation. If this script runs before training, the model and metadata
# files do not exist, so inference cannot happen; load_artifacts() turns that into
# an explicit instruction to run the training script. For daily production use,
# the hard-coded cases would be replaced by tomorrow's forecast from a weather
# API, followed by response-schema, missing-value, type, unit, and feature-order
# validation before prediction.


if __name__ == "__main__":
    sys.exit(main())
