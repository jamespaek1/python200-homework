"""Week 4 warmup exercises: ROC/AUC, grid search, and model persistence."""

import os
import tempfile

# Matplotlib needs a writable cache and a non-interactive backend in headless runs.
os.environ.setdefault(
    "MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "python200-matplotlib-cache")
)

import joblib
import matplotlib
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    RocCurveDisplay,
    classification_report,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Use a non-interactive backend so saving the plot also works without a display.
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Keep generated files beside this script, regardless of the directory from which
# the script is run.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(SCRIPT_DIR, "outputs")
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")
os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


# Synthetic dataset -- binary classification with four informative features.
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=4,
    n_redundant=2,
    random_state=42,
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# --- ROC and AUC ---

# Q1
print("\n--- ROC and AUC: Q1 ---")

# Logistic regression is intentionally trained on the raw data for this question.
lr_clf = LogisticRegression(max_iter=1000, random_state=42)
lr_clf.fit(X_train, y_train)
y_probs_lr = lr_clf.predict_proba(X_test)[:, 1]
lr_auc = roc_auc_score(y_test, y_probs_lr)

# KNN is distance-based, so train and test data must receive the same scaling.
knn_scaler = StandardScaler()
X_train_scaled = knn_scaler.fit_transform(X_train)
X_test_scaled = knn_scaler.transform(X_test)
knn_clf = KNeighborsClassifier(n_neighbors=5)
knn_clf.fit(X_train_scaled, y_train)
y_probs_knn = knn_clf.predict_proba(X_test_scaled)[:, 1]
knn_auc = roc_auc_score(y_test, y_probs_knn)

print(f"Logistic Regression AUC: {lr_auc:.4f}")
print(f"KNN (k=5) AUC:           {knn_auc:.4f}")

# On this fixed dataset, KNN has the higher AUC. That means it is better at ranking
# positive examples above negative examples without depending on one particular
# classification threshold.


# Q2
print("\n--- ROC and AUC: Q2 ---")

lr_fpr, lr_tpr, _ = roc_curve(y_test, y_probs_lr)
knn_fpr, knn_tpr, _ = roc_curve(y_test, y_probs_knn)

fig, ax = plt.subplots(figsize=(7, 6))
RocCurveDisplay.from_predictions(
    y_test, y_probs_lr, name="Logistic Regression", ax=ax
)
RocCurveDisplay.from_predictions(y_test, y_probs_knn, name="KNN (k=5)", ax=ax)
ax.plot([0, 1], [0, 1], "--", color="gray", label="Random classifier")
ax.set_title("ROC Comparison")
ax.legend(loc="lower right")
fig.tight_layout()
roc_path = os.path.join(OUTPUTS_DIR, "roc_comparison.png")
fig.savefig(roc_path, dpi=150)
plt.close(fig)
print(f"ROC comparison saved to {roc_path}")

# ROC points are discrete, so use the available point closest to a TPR of 0.80.
target_tpr = 0.80
lr_target_index = int(np.argmin(np.abs(lr_tpr - target_tpr)))
knn_target_index = int(np.argmin(np.abs(knn_tpr - target_tpr)))
print(
    "Logistic Regression near TPR 0.80: "
    f"TPR={lr_tpr[lr_target_index]:.3f}, FPR={lr_fpr[lr_target_index]:.3f}"
)
print(
    "KNN near TPR 0.80: "
    f"TPR={knn_tpr[knn_target_index]:.3f}, "
    f"FPR={knn_fpr[knn_target_index]:.3f}"
)

# Near TPR=0.80, KNN's FPR is about 0.04 versus logistic regression's 0.55. In
# practice, KNN would catch approximately 80% of positives while causing far fewer
# false alarms among the negative examples than logistic regression.


# Q3
print("\n--- ROC and AUC: Q3 ---")

fpr, tpr, thresholds = roc_curve(y_test, y_probs_lr)
f1_scores = []
for threshold in thresholds:
    y_pred = (y_probs_lr >= threshold).astype(int)
    f1_scores.append(f1_score(y_test, y_pred, zero_division=0))

best_threshold_index = int(np.argmax(f1_scores))
best_threshold = thresholds[best_threshold_index]
best_f1 = f1_scores[best_threshold_index]

print(f"Optimal threshold: {best_threshold:.4f}")
print(f"TPR at optimum:    {tpr[best_threshold_index]:.4f}")
print(f"FPR at optimum:    {fpr[best_threshold_index]:.4f}")
print(f"F1 at optimum:     {best_f1:.4f}")

# The F1-optimal threshold is lower than the default 0.5 in this experiment. I
# would choose a lower threshold when false negatives are especially costly, such
# as screening for a disease, because it raises recall even though it may also
# create more false positives.


# --- GridSearchCV ---

# Q1
print("\n--- GridSearchCV: Q1 ---")

lr_pipe = Pipeline(
    [
        ("scaler", StandardScaler()),
        (
            "clf",
            LogisticRegression(max_iter=1000, random_state=42),
        ),
    ]
)
lr_param_grid = {"clf__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]}
lr_grid_search = GridSearchCV(
    lr_pipe,
    lr_param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=1,
)
lr_grid_search.fit(X_train, y_train)

best_lr_pipe = lr_grid_search.best_estimator_
best_lr_probs = best_lr_pipe.predict_proba(X_test)[:, 1]
best_lr_test_auc = roc_auc_score(y_test, best_lr_probs)

print(f"Best C: {lr_grid_search.best_params_['clf__C']}")
print(f"Best CV AUC: {lr_grid_search.best_score_:.4f}")
print(f"Best estimator test AUC: {best_lr_test_auc:.4f}")

# Fit the default separately so the comparison uses the same leak-free pipeline.
default_lr_pipe = Pipeline(
    [
        ("scaler", StandardScaler()),
        (
            "clf",
            LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        ),
    ]
)
default_lr_pipe.fit(X_train, y_train)
default_lr_auc = roc_auc_score(
    y_test, default_lr_pipe.predict_proba(X_test)[:, 1]
)
auc_change = best_lr_test_auc - default_lr_auc
print(f"Default C=1.0 test AUC: {default_lr_auc:.4f}")
print(f"Test AUC change after tuning: {auc_change:+.4f}")

# I might have started with sklearn's default C=1.0, but grid search selects
# C=100.0 on this dataset. Its test AUC is actually about 0.0003 lower than the
# default model's, a reminder that tuning on CV does not guarantee a holdout gain.


# Q2
print("\n--- GridSearchCV: Q2 ---")

tree_pipe = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("clf", DecisionTreeClassifier(random_state=42)),
    ]
)
tree_param_grid = {"clf__max_depth": [2, 3, 5, 8, None]}
tree_grid_search = GridSearchCV(
    tree_pipe,
    tree_param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=1,
)
tree_grid_search.fit(X_train, y_train)

best_tree_pipe = tree_grid_search.best_estimator_
best_tree_probs = best_tree_pipe.predict_proba(X_test)[:, 1]
best_tree_test_auc = roc_auc_score(y_test, best_tree_probs)

print(f"Best max_depth: {tree_grid_search.best_params_['clf__max_depth']}")
print(f"Best CV AUC: {tree_grid_search.best_score_:.4f}")
print(f"Best estimator test AUC: {best_tree_test_auc:.4f}")

# The tuned decision tree has the stronger test AUC here (about 0.94 versus 0.71),
# so I would take the tree into further development first. I would not use AUC
# alone: I would also compare precision/recall at a useful threshold, stability,
# inference cost, and how easy each model is to explain and maintain.


# Q3
print("\n--- GridSearchCV: Q3 ---")

mean_scores = lr_grid_search.cv_results_["mean_test_score"]
std_scores = lr_grid_search.cv_results_["std_test_score"]
parameter_values = lr_grid_search.cv_results_["param_clf__C"]
sorted_indices = np.argsort(mean_scores)[::-1]

print("Logistic regression CV results (best to worst):")
for index in sorted_indices:
    print(
        f"C={float(parameter_values[index]):>7g} | "
        f"mean AUC={mean_scores[index]:.4f} | "
        f"std AUC={std_scores[index]:.4f}"
    )

# C=100 and C=0.1 have very similar mean AUCs (about 0.773 and 0.772), but C=100
# has the smaller fold standard deviation (about 0.006 versus 0.007). Between
# those two I would choose C=100 because it has both the slightly higher mean and
# the more stable CV score; for a true tie, I would favor stronger regularization.


# --- joblib ---

# Q1
print("\n--- joblib: Q1 ---")

model_path = os.path.join(MODELS_DIR, "warmup_model.pkl")
joblib.dump(best_lr_pipe, model_path)
loaded_clf = joblib.load(model_path)

original_preds = best_lr_pipe.predict(X_test)
loaded_preds = loaded_clf.predict(X_test)

assert (original_preds == loaded_preds).all(), "Predictions do not match!"
print("Predictions match. Model saved and loaded successfully.")

# Saving only logistic regression would discard the scaler's learned training
# means and standard deviations. A loaded bare model would accept raw X_test but
# interpret it on the wrong scale, silently producing unreliable predictions.


# Q2
# --- Simulated prediction script ---
print("\n--- joblib: Q2 / Simulated prediction script ---")

# Load a fresh object from disk, just as a separate prediction script would.
prediction_clf = joblib.load(model_path)

# Three hand-crafted test cases -- raw, unscaled data.
new_samples = np.array(
    [
        [2.5, 1.2, -0.3, 0.8, 1.0, -0.5, 0.2, 0.9, -1.1, 0.4],
        [-1.0, 0.5, 0.9, -0.7, -0.2, 1.3, -0.8, 0.1, 0.5, -0.3],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
)

new_predictions = prediction_clf.predict(new_samples)
new_probabilities = prediction_clf.predict_proba(new_samples)[:, 1]

for row_number, (predicted_class, probability) in enumerate(
    zip(new_predictions, new_probabilities), start=1
):
    print(
        f"Row {row_number}: predicted class={predicted_class}, "
        f"probability of class 1={probability:.4f}"
    )

# The all-zero row is not automatically a 50/50 prediction: the scaler first maps
# each raw zero relative to its training mean, and then the model applies its
# learned coefficients and intercept. Here that produces a class-1 probability of
# about 0.65, so I expect the row to predict class 1.
