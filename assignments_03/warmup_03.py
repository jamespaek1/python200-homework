"""Week 3 warmup exercises: preprocessing, classification, and PCA."""

from __future__ import annotations

import os

# Keep linear-algebra libraries from creating excessive worker threads.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits, load_iris
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_figure(filename: str, figure: plt.Figure | None = None) -> str:
    """Save and close a matplotlib figure in the required outputs folder."""
    if figure is None:
        figure = plt.gcf()
    path = os.path.join(OUTPUT_DIR, filename)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def reconstruct_digit(
    sample_idx: int,
    scores: np.ndarray,
    pca: PCA,
    n_components: int,
) -> np.ndarray:
    """Reconstruct one digit using the first n_components principal components."""
    reconstruction = pca.mean_.copy()
    for i in range(n_components):
        reconstruction = reconstruction + scores[sample_idx, i] * pca.components_[i]
    return reconstruction.reshape(8, 8)


def main() -> None:
    # Run the Iris setup block once and reuse it through the first five sections.
    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target

    print("--- Preprocessing ---")

    # Q1
    print("\nPreprocessing Q1: train/test split")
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

    # Q2
    print("\nPreprocessing Q2: standardize the features")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("mean of each scaled training column:")
    print(X_train_scaled.mean(axis=0))
    # The scaler is fit only on X_train so information from the held-out test
    # set cannot leak into the means and standard deviations used for training.

    print("\n--- KNN ---")

    # Q1
    print("\nKNN Q1: k=5 on unscaled data")
    knn_unscaled = KNeighborsClassifier(n_neighbors=5)
    knn_unscaled.fit(X_train, y_train)
    y_pred_knn = knn_unscaled.predict(X_test)
    knn_unscaled_accuracy = accuracy_score(y_test, y_pred_knn)
    print(f"accuracy: {knn_unscaled_accuracy:.3f}")
    print("classification report:")
    print(
        classification_report(
            y_test,
            y_pred_knn,
            target_names=iris.target_names,
            zero_division=0,
        )
    )

    # Q2
    print("\nKNN Q2: k=5 on scaled data")
    knn_scaled = KNeighborsClassifier(n_neighbors=5)
    knn_scaled.fit(X_train_scaled, y_train)
    y_pred_knn_scaled = knn_scaled.predict(X_test_scaled)
    knn_scaled_accuracy = accuracy_score(y_test, y_pred_knn_scaled)
    print(f"unscaled accuracy: {knn_unscaled_accuracy:.3f}")
    print(f"scaled accuracy:   {knn_scaled_accuracy:.3f}")
    # In this particular split, scaling hurts accuracy slightly (1.00 to 0.93).
    # Iris has only four measurements on fairly similar numeric scales, and the
    # unscaled neighbor relationships happen to separate this test set perfectly.

    # Q3
    print("\nKNN Q3: 5-fold cross-validation for k=5")
    knn_cv_scores = cross_val_score(
        KNeighborsClassifier(n_neighbors=5),
        X_train,
        y_train,
        cv=5,
        scoring="accuracy",
    )
    print(f"fold scores: {knn_cv_scores}")
    print(f"mean CV accuracy: {knn_cv_scores.mean():.3f}")
    print(f"CV standard deviation: {knn_cv_scores.std():.3f}")
    # Cross-validation is more trustworthy than one train/test split because it
    # evaluates the model on several different validation folds rather than one
    # potentially lucky or unlucky set of observations.

    # Q4
    print("\nKNN Q4: compare values of k")
    k_values = [1, 3, 5, 7, 9, 11, 13, 15]
    k_results: dict[int, tuple[float, float]] = {}
    for k in k_values:
        scores = cross_val_score(
            KNeighborsClassifier(n_neighbors=k),
            X_train,
            y_train,
            cv=5,
            scoring="accuracy",
        )
        k_results[k] = (float(scores.mean()), float(scores.std()))
        print(f"k={k:2d}: mean CV accuracy={scores.mean():.3f}")

    best_mean = max(mean for mean, _ in k_results.values())
    tied_best = [k for k, (mean, _) in k_results.items() if np.isclose(mean, best_mean)]
    chosen_k = min(tied_best, key=lambda k: k_results[k][1])
    print(f"chosen k: {chosen_k}")
    # I would choose k=7. It ties k=5 for the highest mean CV accuracy, but its
    # fold-to-fold standard deviation is lower, so its result is more stable.

    print("\n--- Classifier Evaluation ---")

    # Q1
    print("\nClassifier Evaluation Q1: KNN confusion matrix")
    knn_confusion = confusion_matrix(y_test, y_pred_knn)
    print(knn_confusion)
    figure, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=knn_confusion,
        display_labels=iris.target_names,
    ).plot(ax=axis, cmap="Blues", colorbar=False)
    axis.set_title("KNN Confusion Matrix (Iris)")
    print(f"saved plot: {save_figure('knn_confusion_matrix.png', figure)}")
    # There are no errors in this test split, so the unscaled KNN model does not
    # confuse any pair of species. In other splits, versicolor and virginica are
    # usually the most likely pair to overlap.

    print("\n--- The scikit-learn API: Decision Trees ---")

    # Q1
    print("\nDecision Trees Q1: depth-3 classifier")
    decision_tree = DecisionTreeClassifier(max_depth=3, random_state=42)
    decision_tree.fit(X_train, y_train)
    y_pred_tree = decision_tree.predict(X_test)
    tree_accuracy = accuracy_score(y_test, y_pred_tree)
    print(f"Decision Tree accuracy: {tree_accuracy:.3f}")
    print("classification report:")
    print(
        classification_report(
            y_test,
            y_pred_tree,
            target_names=iris.target_names,
            zero_division=0,
        )
    )
    # The Decision Tree reaches about 0.97 accuracy, slightly below the unscaled
    # k=5 KNN model's 1.00 accuracy on this test split.
    # Scaling would not change the tree result because a tree compares one
    # feature with learned thresholds instead of calculating distances.

    print("\n--- Logistic Regression and Regularization ---")

    # Q1
    print("\nLogistic Regression Q1: compare C values")
    coefficient_sizes: dict[float, float] = {}
    for c_value in [0.01, 1.0, 100.0]:
        # liblinear is a binary solver. OneVsRestClassifier applies one
        # liblinear model per Iris class so this remains compatible with current
        # scikit-learn versions while following the requested solver setting.
        logistic_model = OneVsRestClassifier(
            LogisticRegression(
                C=c_value,
                max_iter=1000,
                solver="liblinear",
            )
        )
        logistic_model.fit(X_train_scaled, y_train)
        all_coefficients = np.vstack(
            [estimator.coef_ for estimator in logistic_model.estimators_]
        )
        total_magnitude = float(np.abs(all_coefficients).sum())
        coefficient_sizes[c_value] = total_magnitude
        print(f"C={c_value:6.2f}: total coefficient magnitude={total_magnitude:.3f}")
    # As C increases, the total coefficient magnitude becomes much larger.
    # Larger C means weaker regularization, so the model is allowed to use larger
    # weights; small C shrinks the weights more aggressively toward zero.

    print("\n--- PCA ---")

    # Load the digits data immediately before the PCA questions as requested.
    digits = load_digits()
    X_digits = digits.data
    y_digits = digits.target
    images = digits.images

    # Q1
    print("\nPCA Q1: inspect the digits data")
    print(f"X_digits shape: {X_digits.shape}")
    print(f"images shape:   {images.shape}")

    figure, axes = plt.subplots(1, 10, figsize=(14, 2.2))
    for digit_value, axis in enumerate(axes):
        sample_index = int(np.flatnonzero(y_digits == digit_value)[0])
        axis.imshow(images[sample_index], cmap="gray_r")
        axis.set_title(str(digit_value))
        axis.axis("off")
    figure.suptitle("One Example of Each Digit Class")
    print(f"saved plot: {save_figure('sample_digits.png', figure)}")

    # Q2
    print("\nPCA Q2: two-dimensional projection")
    pca = PCA()
    pca.fit(X_digits)
    scores = pca.transform(X_digits)

    figure, axis = plt.subplots(figsize=(8, 6))
    scatter = axis.scatter(
        scores[:, 0],
        scores[:, 1],
        c=y_digits,
        cmap="tab10",
        s=10,
        alpha=0.75,
    )
    figure.colorbar(scatter, ax=axis, label="Digit")
    axis.set_title("Digits Projected onto the First Two Principal Components")
    axis.set_xlabel("PC1 score")
    axis.set_ylabel("PC2 score")
    print(f"saved plot: {save_figure('pca_2d_projection.png', figure)}")
    # Images of the same digit often form loose clusters, but many clusters
    # overlap because two principal components cannot preserve all of the useful
    # information contained in the original 64 pixel features.

    # Q3
    print("\nPCA Q3: cumulative explained variance")
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    components_for_80 = int(np.argmax(cumulative_variance >= 0.80) + 1)
    print(f"components needed for at least 80% variance: {components_for_80}")

    figure, axis = plt.subplots(figsize=(8, 5))
    component_numbers = np.arange(1, len(cumulative_variance) + 1)
    axis.plot(component_numbers, cumulative_variance, marker="o", markersize=3)
    axis.axhline(0.80, linestyle="--", label="80% variance")
    axis.axvline(
        components_for_80,
        linestyle="--",
        label=f"{components_for_80} components",
    )
    axis.set_title("Cumulative Explained Variance for Digits PCA")
    axis.set_xlabel("Number of principal components")
    axis.set_ylabel("Cumulative explained variance")
    axis.set_ylim(0, 1.02)
    axis.legend()
    print(f"saved plot: {save_figure('pca_variance_explained.png', figure)}")
    # Approximately 13 components are needed to explain 80% of the variance.

    # Q4
    print("\nPCA Q4: reconstruct digits with different component counts")
    reconstruction_counts = [2, 5, 15, 40]
    row_labels = ["Original"] + [f"n={count}" for count in reconstruction_counts]
    figure, axes = plt.subplots(5, 5, figsize=(8, 8))

    for sample_index in range(5):
        axes[0, sample_index].imshow(images[sample_index], cmap="gray_r")
        axes[0, sample_index].set_title(f"Label {y_digits[sample_index]}")
        axes[0, sample_index].axis("off")

    for row_index, n_components in enumerate(reconstruction_counts, start=1):
        for sample_index in range(5):
            reconstruction = reconstruct_digit(
                sample_index,
                scores,
                pca,
                n_components,
            )
            axes[row_index, sample_index].imshow(reconstruction, cmap="gray_r")
            axes[row_index, sample_index].axis("off")

    for row_index, label in enumerate(row_labels):
        axes[row_index, 0].text(
            -0.28,
            0.5,
            label,
            transform=axes[row_index, 0].transAxes,
            ha="right",
            va="center",
            fontsize=10,
            clip_on=False,
        )

    figure.suptitle("PCA Reconstructions of the First Five Digits")
    print(f"saved plot: {save_figure('pca_reconstructions.png', figure)}")
    # The digits become clearly recognizable around 15 components, while 40
    # components are very close to the originals. This broadly matches the
    # variance curve: 13 components capture about 80%, and improvements become
    # more gradual as additional components are added.


if __name__ == "__main__":
    main()
