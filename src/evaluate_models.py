from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
)


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "figures"

PERFORMANCE_FILE = (
    RESULTS_DIR
    / "model_performance.csv"
)

PREDICTIONS_FILE = (
    RESULTS_DIR
    / "test_predictions.csv"
)

RF_TRIALS_FILE = (
    RESULTS_DIR
    / "optuna_random_forest_trials.csv"
)

XGB_TRIALS_FILE = (
    RESULTS_DIR
    / "optuna_xgboost_trials.csv"
)

BEST_MODEL_FILE = (
    RESULTS_DIR
    / "best_model_summary.csv"
)

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# LOAD RESULTS
# =========================================================

print("=" * 70)
print("MODEL EVALUATION")
print("=" * 70)

performance = pd.read_csv(
    PERFORMANCE_FILE
)

predictions = pd.read_csv(
    PREDICTIONS_FILE
)


print(
    f"\nModels evaluated: "
    f"{len(performance)}"
)

print(
    f"Test observations: "
    f"{len(predictions):,}"
)


# =========================================================
# CONTROLLER / MODEL DISPLAY ORDER
# =========================================================

MODEL_ORDER = [
    "Logistic Regression",
    "Random Forest",
    "XGBoost",
]


performance["model"] = pd.Categorical(
    performance["model"],
    categories=MODEL_ORDER,
    ordered=True,
)

performance = (
    performance
    .sort_values("model")
    .reset_index(drop=True)
)


# =========================================================
# 1. MODEL PERFORMANCE COMPARISON
# =========================================================

plot_metrics = [
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
]

plot_df = (
    performance[
        [
            "model",
            *plot_metrics,
        ]
    ]
    .set_index("model")
)


plt.figure(
    figsize=(10, 6)
)

plot_df.plot(
    kind="bar",
    ax=plt.gca(),
)

plt.ylabel(
    "Score"
)

plt.xlabel(
    "Model"
)

plt.title(
    "Machine Learning Model Performance Comparison"
)

plt.ylim(
    0,
    1
)

plt.xticks(
    rotation=0
)

plt.legend(
    title="Metric"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "11_model_performance_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 2. F1-SCORE COMPARISON
# =========================================================

plt.figure(
    figsize=(8, 5)
)

plt.bar(
    performance["model"].astype(str),
    performance["f1_score"],
)

plt.ylabel(
    "F1-score"
)

plt.xlabel(
    "Model"
)

plt.title(
    "F1-Score Comparison"
)

plt.ylim(
    0,
    1
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "12_f1_score_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 3. RECALL COMPARISON
# =========================================================

plt.figure(
    figsize=(8, 5)
)

plt.bar(
    performance["model"].astype(str),
    performance["recall"],
)

plt.ylabel(
    "Recall"
)

plt.xlabel(
    "Model"
)

plt.title(
    "Recall for Serious/Fatal Crashes"
)

plt.ylim(
    0,
    1
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "13_recall_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 4. ROC-AUC COMPARISON
# =========================================================

plt.figure(
    figsize=(8, 5)
)

plt.bar(
    performance["model"].astype(str),
    performance["roc_auc"],
)

plt.ylabel(
    "ROC-AUC"
)

plt.xlabel(
    "Model"
)

plt.title(
    "ROC-AUC Comparison"
)

plt.ylim(
    0,
    1
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "14_roc_auc_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# ACTUAL TARGET
# =========================================================

y_true = predictions[
    "actual_severe_crash"
].astype(int)


# =========================================================
# 5. LOGISTIC REGRESSION CONFUSION MATRIX
# =========================================================

logistic_pred = predictions[
    "logistic_prediction"
].astype(int)


cm = confusion_matrix(
    y_true,
    logistic_pred,
)


display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Slight",
        "Serious/Fatal",
    ],
)

display.plot(
    values_format="d",
)

plt.title(
    "Logistic Regression Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "15_confusion_matrix_logistic.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 6. RANDOM FOREST CONFUSION MATRIX
# =========================================================

rf_pred = predictions[
    "random_forest_prediction"
].astype(int)


cm = confusion_matrix(
    y_true,
    rf_pred,
)


display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Slight",
        "Serious/Fatal",
    ],
)

display.plot(
    values_format="d",
)

plt.title(
    "Random Forest Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "16_confusion_matrix_random_forest.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 7. XGBOOST CONFUSION MATRIX
# =========================================================

xgb_pred = predictions[
    "xgboost_prediction"
].astype(int)


cm = confusion_matrix(
    y_true,
    xgb_pred,
)


display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Slight",
        "Serious/Fatal",
    ],
)

display.plot(
    values_format="d",
)

plt.title(
    "XGBoost Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "17_confusion_matrix_xgboost.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 8. ROC CURVES
# =========================================================

roc_data = {
    "Logistic Regression":
        predictions[
            "logistic_probability"
        ],

    "Random Forest":
        predictions[
            "random_forest_probability"
        ],

    "XGBoost":
        predictions[
            "xgboost_probability"
        ],
}


plt.figure(
    figsize=(8, 6)
)


for model_name, probabilities in roc_data.items():

    fpr, tpr, _ = roc_curve(
        y_true,
        probabilities,
    )

    roc_auc_value = auc(
        fpr,
        tpr,
    )

    plt.plot(
        fpr,
        tpr,
        label=(
            f"{model_name} "
            f"(AUC = {roc_auc_value:.3f})"
        ),
    )


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random classifier",
)


plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.title(
    "ROC Curves for Crash Severity Models"
)

plt.legend(
    loc="lower right"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "18_roc_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# OPTUNA HELPER
# =========================================================

def create_optuna_history(
    trials_file,
    model_name,
    output_name
):

    if not trials_file.exists():

        print(
            f"\nOptuna trial file not found: "
            f"{trials_file}"
        )

        return


    trials = pd.read_csv(
        trials_file
    )


    if "value" not in trials.columns:

        print(
            f"\nNo objective values found for "
            f"{model_name}."
        )

        return


    valid_trials = trials[
        trials["value"].notna()
    ].copy()


    if valid_trials.empty:
        return


    valid_trials[
        "trial_number"
    ] = range(
        1,
        len(valid_trials) + 1
    )


    valid_trials[
        "best_so_far"
    ] = (
        valid_trials[
            "value"
        ]
        .cummax()
    )


    plt.figure(
        figsize=(9, 5)
    )


    plt.plot(
        valid_trials[
            "trial_number"
        ],
        valid_trials[
            "value"
        ],
        marker="o",
        label="Trial F1-score",
    )


    plt.plot(
        valid_trials[
            "trial_number"
        ],
        valid_trials[
            "best_so_far"
        ],
        linewidth=2,
        label="Best F1-score so far",
    )


    plt.xlabel(
        "Optuna Trial"
    )

    plt.ylabel(
        "Validation F1-score"
    )

    plt.title(
        f"Optuna Optimization History — {model_name}"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR
        / output_name,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =========================================================
# 9. RANDOM FOREST OPTUNA HISTORY
# =========================================================

create_optuna_history(
    RF_TRIALS_FILE,
    "Random Forest",
    "19_optuna_random_forest_history.png",
)


# =========================================================
# 10. XGBOOST OPTUNA HISTORY
# =========================================================

create_optuna_history(
    XGB_TRIALS_FILE,
    "XGBoost",
    "20_optuna_xgboost_history.png",
)


# =========================================================
# IDENTIFY BEST MODEL
# =========================================================

ranking = (
    performance
    .sort_values(
        "f1_score",
        ascending=False
    )
    .reset_index(
        drop=True
    )
)


best = ranking.iloc[0]


best_summary = pd.DataFrame(
    [
        {
            "best_model":
                str(best["model"]),

            "accuracy":
                best["accuracy"],

            "precision":
                best["precision"],

            "recall":
                best["recall"],

            "f1_score":
                best["f1_score"],

            "roc_auc":
                best["roc_auc"],
        }
    ]
)


best_summary.to_csv(
    BEST_MODEL_FILE,
    index=False
)


# =========================================================
# PRINT RESULTS
# =========================================================

print(
    "\n" + "=" * 70
)

print(
    "MODEL PERFORMANCE"
)

print(
    "=" * 70
)


print(
    "\n"
    + ranking.to_string(
        index=False
    )
)


print(
    "\n" + "=" * 70
)

print(
    "BEST MODEL"
)

print(
    "=" * 70
)


print(
    f"\nModel: "
    f"{best['model']}"
)

print(
    f"Accuracy: "
    f"{best['accuracy']:.4f}"
)

print(
    f"Precision: "
    f"{best['precision']:.4f}"
)

print(
    f"Recall: "
    f"{best['recall']:.4f}"
)

print(
    f"F1-score: "
    f"{best['f1_score']:.4f}"
)

print(
    f"ROC-AUC: "
    f"{best['roc_auc']:.4f}"
)


print(
    "\n" + "=" * 70
)

print(
    "MODEL EVALUATION COMPLETED"
)

print(
    "=" * 70
)


print(
    f"\nBest-model summary saved to:\n"
    f"{BEST_MODEL_FILE}"
)

print(
    f"\nFigures saved to:\n"
    f"{FIGURES_DIR}"
)