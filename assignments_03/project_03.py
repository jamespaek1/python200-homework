"""Week 3 mini-project: compare classifiers on the UCI Spambase dataset."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

# Keep linear-algebra libraries from creating excessive worker threads.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATA_FILENAME = "spambase.csv"
UCI_DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "spambase/spambase.data"
)

# The first 57 columns are numeric email features and the last column is the
# binary target. These names follow the UCI Spambase documentation.
SPAMBASE_COLUMNS = [
    "word_freq_make",
    "word_freq_address",
    "word_freq_all",
    "word_freq_3d",
    "word_freq_our",
    "word_freq_over",
    "word_freq_remove",
    "word_freq_internet",
    "word_freq_order",
    "word_freq_mail",
    "word_freq_receive",
    "word_freq_will",
    "word_freq_people",
    "word_freq_report",
    "word_freq_addresses",
    "word_freq_free",
    "word_freq_business",
    "word_freq_email",
    "word_freq_you",
    "word_freq_credit",
    "word_freq_your",
    "word_freq_font",
    "word_freq_000",
    "word_freq_money",
    "word_freq_hp",
    "word_freq_hpl",
    "word_freq_george",
    "word_freq_650",
    "word_freq_lab",
    "word_freq_labs",
    "word_freq_telnet",
    "word_freq_857",
    "word_freq_data",
    "word_freq_415",
    "word_freq_85",
    "word_freq_technology",
    "word_freq_1999",
    "word_freq_parts",
    "word_freq_pm",
    "word_freq_direct",
    "word_freq_cs",
    "word_freq_meeting",
    "word_freq_original",
    "word_freq_project",
    "word_freq_re",
    "word_freq_edu",
    "word_freq_table",
    "word_freq_conference",
    "char_freq_;",
    "char_freq_(",
    "char_freq_[",
    "char_freq_!",
    "char_freq_$",
    "char_freq_#",
    "capital_run_length_average",
    "capital_run_length_longest",
    "capital_run_length_total",
    "spam_label",
]


@dataclass
class ModelResult:
    """Store the fitted model and its held-out test results."""

    model: Any
    accuracy: float
    predictions: np.ndarray


def save_figure(filename: str, figure: plt.Figure | None = None) -> str:
    """Save and close a matplotlib figure in the outputs directory."""
    if figure is None:
        figure = plt.gcf()
    path = os.path.join(OUTPUT_DIR, filename)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def load_spambase() -> tuple[pd.DataFrame, str]:
    """Load the bundled CSV, with the official UCI file as a fallback."""
    local_path = os.path.join(BASE_DIR, DATA_FILENAME)
    if os.path.exists(local_path):
        data = pd.read_csv(local_path)
        source = local_path
    else:
        try:
            data = pd.read_csv(
                UCI_DATA_URL,
                header=None,
                names=SPAMBASE_COLUMNS,
            )
            source = UCI_DATA_URL
        except Exception as error:
            raise FileNotFoundError(
                f"Could not load {DATA_FILENAME}. Put it in {BASE_DIR} or "
                "run while connected to the internet."
            ) from error

    if list(data.columns) != SPAMBASE_COLUMNS:
        raise ValueError(
            "The Spambase file does not have the expected 58 columns in the "
            "expected order."
        )
    return data, source


def make_class_boxplot(
    data: pd.DataFrame,
    feature: str,
    filename: str,
    title: str,
) -> str:
    """Create a spam-versus-ham boxplot for one feature."""
    ham_values = data.loc[data["spam_label"] == 0, feature]
    spam_values = data.loc[data["spam_label"] == 1, feature]

    figure, axis = plt.subplots(figsize=(7, 5))
    axis.boxplot(
        [ham_values, spam_values],
        showfliers=False,
        showmeans=True,
    )
    axis.set_xticks([1, 2], ["Ham (0)", "Spam (1)"])
    axis.set_title(title)
    axis.set_xlabel("Email class")
    axis.set_ylabel(feature)
    axis.text(
        0.99,
        0.98,
        "Outliers hidden for readability",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=9,
    )
    return save_figure(filename, figure)


def evaluate_classifier(
    name: str,
    model: Any,
    X_train: Any,
    X_test: Any,
    y_train: pd.Series,
    y_test: pd.Series,
) -> ModelResult:
    """Fit a classifier and print accuracy plus a full classification report."""
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, predictions))

    print(f"\n{name}")
    print(f"accuracy: {accuracy:.4f}")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["ham", "spam"],
            zero_division=0,
        )
    )
    return ModelResult(model=model, accuracy=accuracy, predictions=predictions)


def print_top_importances(
    model: DecisionTreeClassifier | RandomForestClassifier,
    feature_names: list[str],
    model_name: str,
    top_n: int = 10,
) -> pd.Series:
    """Print and return the most important features for a tree model."""
    importances = pd.Series(
        model.feature_importances_,
        index=feature_names,
        name="importance",
    ).sort_values(ascending=False)
    top_importances = importances.head(top_n)
    print(f"\nTop {top_n} features for {model_name}:")
    for feature, importance in top_importances.items():
        print(f"{feature:30s}: {importance:.4f}")
    return top_importances


def main() -> None:
    print("--- Task 1: Load and Explore ---")
    df, data_source = load_spambase()
    print(f"data source: {data_source}")
    print(f"dataset shape: {df.shape}")
    print(f"number of emails: {len(df)}")
    print(f"number of feature columns: {df.shape[1] - 1}")
    print(f"total missing values: {int(df.isna().sum().sum())}")
    print("\nfirst five rows:")
    print(df.head())

    class_counts = df["spam_label"].value_counts().sort_index()
    class_percentages = df["spam_label"].value_counts(normalize=True).sort_index() * 100
    print("\nclass counts (0=ham, 1=spam):")
    print(class_counts)
    print("\nclass percentages:")
    print(class_percentages.round(2))
    majority_baseline = float(class_counts.max() / class_counts.sum())
    print(f"majority-class baseline accuracy: {majority_baseline:.4f}")
    # The classes are moderately imbalanced: about 61% ham and 39% spam. A model
    # that predicts every email as ham would already be about 61% accurate, so a
    # raw accuracy score must be compared with precision, recall, F1, and the
    # confusion matrix instead of being interpreted by itself.

    key_features = [
        "word_freq_free",
        "char_freq_!",
        "capital_run_length_total",
    ]
    print("\nsummary statistics for selected features by class:")
    for feature in key_features:
        print(f"\n{feature}")
        print(
            df.groupby("spam_label")[feature]
            .agg(["mean", "median", "std", "min", "max"])
            .round(3)
        )

    print(
        "saved plot:",
        make_class_boxplot(
            df,
            "word_freq_free",
            "word_freq_free_boxplot.png",
            "Frequency of 'free' in Ham vs Spam",
        ),
    )
    # Spam emails have a clearly higher median and average frequency for "free",
    # although both classes include many zeros and some large outliers.

    print(
        "saved plot:",
        make_class_boxplot(
            df,
            "char_freq_!",
            "char_freq_exclamation_boxplot.png",
            "Frequency of Exclamation Marks in Ham vs Spam",
        ),
    )
    # Exclamation marks separate the classes strongly: most ham values are zero,
    # while spam commonly has a positive frequency, though the distributions
    # still overlap.

    print(
        "saved plot:",
        make_class_boxplot(
            df,
            "capital_run_length_total",
            "capital_run_length_total_boxplot.png",
            "Total Capital-Letter Run Length in Ham vs Spam",
        ),
    )
    # Spam has a much higher central value for total capital letters, but both
    # classes are highly right-skewed and contain extreme outliers.

    word_frequency_columns = [
        column for column in df.columns if column.startswith("word_freq_")
    ]
    overall_word_zero_share = float(
        (df[word_frequency_columns] == 0).to_numpy().mean()
    )
    print(
        f"\nshare of all word-frequency cells equal to zero: "
        f"{overall_word_zero_share:.3f}"
    )
    print("fraction equal to zero for selected features:")
    for feature in ["word_freq_free", "char_freq_!"]:
        zero_rates = df.groupby("spam_label")[feature].apply(
            lambda values: float((values == 0).mean())
        )
        print(f"{feature}:\n{zero_rates.round(3)}")

    print("\nlargest raw feature maxima:")
    print(
        df.drop(columns="spam_label")
        .max()
        .sort_values(ascending=False)
        .head(10)
    )
    # About 83% of the word-frequency cells are zero, which means the data is
    # sparse and heavily right-skewed: most emails do not use most tracked words.
    # Word/character frequencies are percentages, while capital-run features are
    # counts that can reach thousands. This scale mismatch can dominate distance
    # calculations in KNN and coefficient optimization in logistic regression,
    # which is why scaling is important for those models. Trees split one feature
    # at a time, so their predictions do not require scaling.

    print("\n--- Task 2: Prepare Your Data ---")
    X = df.drop(columns="spam_label")
    y = df["spam_label"]
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape:  {X_test.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_test shape:  {y_test.shape}")
    # Stratification keeps the spam/ham proportion similar in both sets. The
    # fixed random_state makes results reproducible. The test set is kept fully
    # separate until evaluation.

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    # The scaler is fit on the training data only to prevent test-set leakage.

    print("\nPCA preprocessing")
    pca = PCA()
    pca.fit(X_train_scaled)
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    n_components_90 = int(np.argmax(cumulative_variance >= 0.90) + 1)
    print(f"components needed for at least 90% variance: {n_components_90}")
    print(f"variance explained at n: {cumulative_variance[n_components_90 - 1]:.4f}")

    figure, axis = plt.subplots(figsize=(8, 5))
    component_numbers = np.arange(1, len(cumulative_variance) + 1)
    axis.plot(component_numbers, cumulative_variance, marker="o", markersize=3)
    axis.axhline(0.90, linestyle="--", label="90% variance")
    axis.axvline(
        n_components_90,
        linestyle="--",
        label=f"{n_components_90} components",
    )
    axis.set_title("Spambase PCA: Cumulative Explained Variance")
    axis.set_xlabel("Number of principal components")
    axis.set_ylabel("Cumulative explained variance")
    axis.set_ylim(0, 1.02)
    axis.legend()
    print(
        "saved plot:",
        save_figure("spambase_pca_variance_explained.png", figure),
    )

    X_train_pca = pca.transform(X_train_scaled)[:, :n_components_90]
    X_test_pca = pca.transform(X_test_scaled)[:, :n_components_90]
    print(f"X_train_pca shape: {X_train_pca.shape}")
    print(f"X_test_pca shape:  {X_test_pca.shape}")
    # PCA is fit only on scaled training data. Scaling first prevents the large
    # capital-run count features from dominating the directions of variance.

    print("\n--- Task 3: A Classifier Comparison ---")
    results: dict[str, ModelResult] = {}

    results["KNN unscaled"] = evaluate_classifier(
        "KNN (k=5) on unscaled data",
        KNeighborsClassifier(n_neighbors=5),
        X_train,
        X_test,
        y_train,
        y_test,
    )

    results["KNN scaled"] = evaluate_classifier(
        "KNN (k=5) on scaled data",
        KNeighborsClassifier(n_neighbors=5),
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
    )

    results["KNN PCA"] = evaluate_classifier(
        "KNN (k=5) on PCA-reduced data",
        KNeighborsClassifier(n_neighbors=5),
        X_train_pca,
        X_test_pca,
        y_train,
        y_test,
    )
    print(
        "KNN comparison: "
        f"unscaled={results['KNN unscaled'].accuracy:.4f}, "
        f"scaled={results['KNN scaled'].accuracy:.4f}, "
        f"PCA={results['KNN PCA'].accuracy:.4f}"
    )
    # Scaling produces a large improvement because raw capital-run counts would
    # otherwise dominate Euclidean distance. PCA is very close to scaled KNN;
    # in the held-out split it is slightly lower, so reduction does not improve
    # this particular test score even though cross-validation may tell a slightly
    # different story.

    print("\nDecision Tree depth experiment")
    depth_results: dict[str, tuple[float, float]] = {}
    for depth in [3, 5, 10, None]:
        depth_model = DecisionTreeClassifier(max_depth=depth, random_state=42)
        depth_model.fit(X_train, y_train)
        depth_label = "None" if depth is None else str(depth)
        train_accuracy = float(depth_model.score(X_train, y_train))
        test_accuracy = float(depth_model.score(X_test, y_test))
        depth_results[depth_label] = (train_accuracy, test_accuracy)
        print(
            f"max_depth={depth_label:>4s}: "
            f"train accuracy={train_accuracy:.4f}, "
            f"test accuracy={test_accuracy:.4f}"
        )
    # Training accuracy rises continuously with depth and the unlimited tree
    # nearly memorizes the training set. Test accuracy improves much less, so the
    # widening train/test gap is direct evidence of overfitting.

    chosen_tree_depth = 10
    results["Decision Tree"] = evaluate_classifier(
        f"Decision Tree (max_depth={chosen_tree_depth})",
        DecisionTreeClassifier(
            max_depth=chosen_tree_depth,
            random_state=42,
        ),
        X_train,
        X_test,
        y_train,
        y_test,
    )
    # I would deploy depth 10 rather than the unlimited tree. It preserves almost
    # all of the held-out accuracy while reducing memorization, model size, and
    # sensitivity to small changes in the training sample.

    results["Random Forest"] = evaluate_classifier(
        "Random Forest (100 trees)",
        RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=1,
        ),
        X_train,
        X_test,
        y_train,
        y_test,
    )

    results["Logistic scaled"] = evaluate_classifier(
        "Logistic Regression on scaled data",
        LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver="liblinear",
        ),
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
    )

    results["Logistic PCA"] = evaluate_classifier(
        "Logistic Regression on PCA-reduced data",
        LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver="liblinear",
        ),
        X_train_pca,
        X_test_pca,
        y_train,
        y_test,
    )
    print(
        "Logistic comparison: "
        f"scaled={results['Logistic scaled'].accuracy:.4f}, "
        f"PCA={results['Logistic PCA'].accuracy:.4f}"
    )
    # Logistic regression performs better with all scaled features than with the
    # 90%-variance PCA representation. PCA preserves overall variance, not
    # necessarily the lower-variance directions that best separate spam and ham.

    print("\nHeld-out accuracy summary:")
    for name, result in sorted(
        results.items(),
        key=lambda item: item[1].accuracy,
        reverse=True,
    ):
        print(f"{name:20s}: {result.accuracy:.4f}")

    best_model_name, best_result = max(
        results.items(),
        key=lambda item: item[1].accuracy,
    )
    print(f"\nbest held-out model: {best_model_name}")
    print(f"best held-out accuracy: {best_result.accuracy:.4f}")
    # The Random Forest performs best, followed by scaled logistic regression.
    # Scaling is essential for KNN, while PCA does not beat the full scaled data
    # for either held-out KNN or logistic regression. For a spam filter, accuracy
    # is not enough: I would prioritize minimizing false positives because losing
    # a legitimate message can be more harmful than allowing one spam message
    # through. That means spam precision and the ham-to-spam error count deserve
    # special attention, while still maintaining useful spam recall.

    best_confusion = confusion_matrix(y_test, best_result.predictions)
    true_negative, false_positive, false_negative, true_positive = (
        best_confusion.ravel()
    )
    print("\nbest model confusion matrix:")
    print(best_confusion)
    print(f"true negatives:  {true_negative}")
    print(f"false positives: {false_positive}")
    print(f"false negatives: {false_negative}")
    print(f"true positives:  {true_positive}")

    figure, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=best_confusion,
        display_labels=["Ham", "Spam"],
    ).plot(ax=axis, cmap="Blues", colorbar=False)
    axis.set_title(f"Best Model Confusion Matrix: {best_model_name}")
    print(
        "saved plot:",
        save_figure("best_model_confusion_matrix.png", figure),
    )
    # The best model makes more false negatives than false positives: more spam
    # gets through than legitimate mail is incorrectly blocked. For the priority
    # chosen above, that is the preferable direction of error, though both should
    # still be monitored.

    chosen_tree_model = results["Decision Tree"].model
    random_forest_model = results["Random Forest"].model
    tree_top_features = print_top_importances(
        chosen_tree_model,
        feature_names,
        f"Decision Tree (depth {chosen_tree_depth})",
    )
    forest_top_features = print_top_importances(
        random_forest_model,
        feature_names,
        "Random Forest",
    )

    forest_plot_data = forest_top_features.sort_values()
    figure, axis = plt.subplots(figsize=(9, 6))
    axis.barh(forest_plot_data.index, forest_plot_data.values)
    axis.set_title("Top 10 Random Forest Feature Importances")
    axis.set_xlabel("Importance")
    axis.set_ylabel("Feature")
    print("saved plot:", save_figure("feature_importances.png", figure))

    shared_top_features = set(tree_top_features.index).intersection(
        forest_top_features.index
    )
    print(
        "features appearing in both models' top 10:",
        sorted(shared_top_features),
    )
    # The models agree on several strong signals, especially dollar signs,
    # exclamation marks, "remove," "free," HP-related words, and capital-letter
    # behavior. The forest spreads importance across more features because its
    # many trees see different samples and feature subsets; the single tree puts
    # much more weight on its first few splits. These results match the intuition
    # that promotional words, punctuation, and long capital runs are spam clues.

    print("\n--- Task 4: Cross-Validation ---")
    cv_models: dict[str, Any] = {
        "KNN unscaled": KNeighborsClassifier(n_neighbors=5),
        "KNN scaled": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "KNN PCA": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_components_90)),
                ("classifier", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=chosen_tree_depth,
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=1,
        ),
        "Logistic scaled": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=1.0,
                        max_iter=1000,
                        solver="liblinear",
                    ),
                ),
            ]
        ),
        "Logistic PCA": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_components_90)),
                (
                    "classifier",
                    LogisticRegression(
                        C=1.0,
                        max_iter=1000,
                        solver="liblinear",
                    ),
                ),
            ]
        ),
    }

    cv_results: dict[str, tuple[float, float]] = {}
    for name, model in cv_models.items():
        fold_scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=5,
            scoring="accuracy",
        )
        mean_score = float(fold_scores.mean())
        standard_deviation = float(fold_scores.std())
        cv_results[name] = (mean_score, standard_deviation)
        print(f"\n{name}")
        print(f"fold scores: {np.round(fold_scores, 4)}")
        print(f"mean CV accuracy: {mean_score:.4f}")
        print(f"CV standard deviation: {standard_deviation:.4f}")

    most_accurate_cv = max(cv_results, key=lambda name: cv_results[name][0])
    most_stable_cv = min(cv_results, key=lambda name: cv_results[name][1])
    print(f"\nmost accurate by mean CV score: {most_accurate_cv}")
    print(f"most stable by lowest CV standard deviation: {most_stable_cv}")
    # Random Forest has the highest mean cross-validation accuracy and remains
    # reasonably stable. Logistic regression has the smallest fold-to-fold
    # variance. The overall ranking agrees with the single split: Random Forest
    # leads, logistic regression is strong, scaled KNN is respectable, and raw
    # KNN is much weaker. PCA helps KNN slightly in cross-validation even though
    # it was marginally worse on the one held-out test split, showing why a
    # multi-fold estimate is more reliable than one comparison.

    print("\n--- Task 5: Building Prediction Pipelines ---")
    best_tree_pipeline = Pipeline(
        [
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=1,
                ),
            )
        ]
    )
    best_tree_pipeline.fit(X_train, y_train)
    tree_pipeline_predictions = best_tree_pipeline.predict(X_test)
    tree_pipeline_accuracy = float(
        accuracy_score(y_test, tree_pipeline_predictions)
    )
    print("\nBest tree-based pipeline: Random Forest")
    print(f"pipeline accuracy: {tree_pipeline_accuracy:.4f}")
    print(
        classification_report(
            y_test,
            tree_pipeline_predictions,
            target_names=["ham", "spam"],
            zero_division=0,
        )
    )
    print(
        "matches earlier manual Random Forest accuracy:",
        np.isclose(
            tree_pipeline_accuracy,
            results["Random Forest"].accuracy,
        ),
    )

    non_tree_pipeline_options: dict[str, Pipeline] = {
        "KNN unscaled": Pipeline(
            [("classifier", KNeighborsClassifier(n_neighbors=5))]
        ),
        "KNN scaled": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "KNN PCA": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_components_90)),
                ("classifier", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "Logistic scaled": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=1.0,
                        max_iter=1000,
                        solver="liblinear",
                    ),
                ),
            ]
        ),
        "Logistic PCA": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_components_90)),
                (
                    "classifier",
                    LogisticRegression(
                        C=1.0,
                        max_iter=1000,
                        solver="liblinear",
                    ),
                ),
            ]
        ),
    }
    best_non_tree_name = max(
        non_tree_pipeline_options,
        key=lambda name: results[name].accuracy,
    )
    best_non_tree_pipeline = non_tree_pipeline_options[best_non_tree_name]
    best_non_tree_pipeline.fit(X_train, y_train)
    non_tree_pipeline_predictions = best_non_tree_pipeline.predict(X_test)
    non_tree_pipeline_accuracy = float(
        accuracy_score(y_test, non_tree_pipeline_predictions)
    )
    print(f"\nBest non-tree pipeline: {best_non_tree_name}")
    print(f"pipeline accuracy: {non_tree_pipeline_accuracy:.4f}")
    print(
        classification_report(
            y_test,
            non_tree_pipeline_predictions,
            target_names=["ham", "spam"],
            zero_division=0,
        )
    )
    print(
        "matches earlier manual non-tree accuracy:",
        np.isclose(
            non_tree_pipeline_accuracy,
            results[best_non_tree_name].accuracy,
        ),
    )
    # The pipelines do not have the same structure. Random Forest needs only the
    # classifier because trees are insensitive to feature scale. The best
    # non-tree model is logistic regression with a StandardScaler first; PCA is
    # omitted because it reduced held-out accuracy. Packaging preprocessing and
    # prediction together prevents skipped or reordered steps, fits transforms
    # only on training data, and gives another developer or production service a
    # single reusable object with fit(), predict(), and score() methods.


if __name__ == "__main__":
    main()
