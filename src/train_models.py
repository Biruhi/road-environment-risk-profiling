from pathlib import Path

import json
import joblib
import optuna
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBClassifier


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

INPUT_FILE = (
    DATA_DIR
    / "stats19_road_environment_clean.csv"
)

RESULTS_FILE = (
    RESULTS_DIR
    / "model_performance.csv"
)

TEST_PREDICTIONS_FILE = (
    RESULTS_DIR
    / "test_predictions.csv"
)

OPTUNA_RESULTS_FILE = (
    RESULTS_DIR
    / "optuna_best_parameters.json"
)

RF_STUDY_FILE = (
    RESULTS_DIR
    / "optuna_random_forest_trials.csv"
)

XGB_STUDY_FILE = (
    RESULTS_DIR
    / "optuna_xgboost_trials.csv"
)

MODELS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# SETTINGS
# =========================================================

RANDOM_STATE = 42

TEST_SIZE = 0.20

VALIDATION_SIZE = 0.25

N_TRIALS_RF = 30

N_TRIALS_XGB = 30


# =========================================================
# LOAD CLEAN DATA
# =========================================================

print("=" * 70)
print("STATS19 MODEL TRAINING WITH OPTUNA")
print("=" * 70)

df = pd.read_csv(
    INPUT_FILE
)

print(
    f"\nRows loaded: {len(df):,}"
)

print(
    f"Columns loaded: {df.shape[1]}"
)


# =========================================================
# TARGET
# =========================================================

TARGET = "severe_crash"

y = df[
    TARGET
].astype(int)


# =========================================================
# MODEL FEATURES
# =========================================================
#
# Numeric codes are used internally for modeling.
#
# Official DfT labels are reserved for:
#
# - tables
# - figures
# - SHAP interpretation
# - risk profiles
# - Streamlit dashboard
#
# collision_severity is excluded because it directly
# defines the target.
# =========================================================

numeric_features = [
    "speed_limit_model",
    "number_of_vehicles",
]

categorical_features = [
    "first_road_class",
    "road_type",
    "junction_detail",
    "junction_control",
    "pedestrian_crossing",
    "light_conditions",
    "weather_conditions",
    "road_surface_conditions",
    "special_conditions_at_site",
    "carriageway_hazards",
    "urban_or_rural_area",
]


features = (
    numeric_features
    + categorical_features
)


X = df[
    features
].copy()


# =========================================================
# TRAIN / TEST SPLIT
# =========================================================
#
# Test data are kept completely untouched during
# hyperparameter tuning.
# =========================================================

X_train_full, X_test, y_train_full, y_test = (
    train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
)


# =========================================================
# TRAIN / VALIDATION SPLIT
# =========================================================
#
# Optuna uses only the validation set.
#
# With VALIDATION_SIZE = 0.25:
#
# Original data:
# 80% full training
# 20% test
#
# Within the 80% training portion:
# 75% train
# 25% validation
#
# Approximate total:
# 60% tuning train
# 20% validation
# 20% final test
# =========================================================

X_train, X_valid, y_train, y_valid = (
    train_test_split(
        X_train_full,
        y_train_full,
        test_size=VALIDATION_SIZE,
        stratify=y_train_full,
        random_state=RANDOM_STATE,
    )
)


print(
    f"\nTraining rows for tuning: "
    f"{len(X_train):,}"
)

print(
    f"Validation rows: "
    f"{len(X_valid):,}"
)

print(
    f"Final test rows: "
    f"{len(X_test):,}"
)

print(
    f"\nTraining severe-crash rate: "
    f"{y_train.mean() * 100:.2f}%"
)

print(
    f"Validation severe-crash rate: "
    f"{y_valid.mean() * 100:.2f}%"
)

print(
    f"Test severe-crash rate: "
    f"{y_test.mean() * 100:.2f}%"
)


# =========================================================
# PREPROCESSING
# =========================================================

numeric_transformer = Pipeline(
    steps=[
        (
            "scaler",
            StandardScaler(),
        )
    ]
)


categorical_transformer = Pipeline(
    steps=[
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True,
            ),
        )
    ]
)


preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_transformer,
            numeric_features,
        ),
        (
            "categorical",
            categorical_transformer,
            categorical_features,
        ),
    ]
)


# =========================================================
# HELPER FUNCTION
# =========================================================

def evaluate_model(
    model,
    X_eval,
    y_eval
):

    predictions = model.predict(
        X_eval
    )

    probabilities = model.predict_proba(
        X_eval
    )[:, 1]

    metrics = {
        "accuracy": accuracy_score(
            y_eval,
            predictions,
        ),

        "precision": precision_score(
            y_eval,
            predictions,
            zero_division=0,
        ),

        "recall": recall_score(
            y_eval,
            predictions,
            zero_division=0,
        ),

        "f1_score": f1_score(
            y_eval,
            predictions,
            zero_division=0,
        ),

        "roc_auc": roc_auc_score(
            y_eval,
            probabilities,
        ),
    }

    return (
        metrics,
        predictions,
        probabilities,
    )


# =========================================================
# 1. LOGISTIC REGRESSION BASELINE
# =========================================================

print(
    "\n" + "=" * 70
)

print(
    "1. LOGISTIC REGRESSION BASELINE"
)

print(
    "=" * 70
)


logistic_model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor,
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
    ]
)


logistic_model.fit(
    X_train_full,
    y_train_full,
)


logistic_metrics, logistic_pred, logistic_prob = (
    evaluate_model(
        logistic_model,
        X_test,
        y_test,
    )
)


joblib.dump(
    logistic_model,
    MODELS_DIR
    / "logistic_regression.joblib",
)


print(
    f"\nF1-score: "
    f"{logistic_metrics['f1_score']:.4f}"
)

print(
    f"ROC-AUC: "
    f"{logistic_metrics['roc_auc']:.4f}"
)


# =========================================================
# 2. OPTUNA RANDOM FOREST
# =========================================================

print(
    "\n" + "=" * 70
)

print(
    "2. OPTUNA RANDOM FOREST TUNING"
)

print(
    "=" * 70
)


def random_forest_objective(
    trial
):

    params = {

        "n_estimators":
            trial.suggest_int(
                "n_estimators",
                150,
                500,
                step=50,
            ),

        "max_depth":
            trial.suggest_int(
                "max_depth",
                4,
                25,
            ),

        "min_samples_split":
            trial.suggest_int(
                "min_samples_split",
                2,
                15,
            ),

        "min_samples_leaf":
            trial.suggest_int(
                "min_samples_leaf",
                1,
                10,
            ),

        "max_features":
            trial.suggest_categorical(
                "max_features",
                [
                    "sqrt",
                    "log2",
                    None,
                ],
            ),
    }


    model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "classifier",
                RandomForestClassifier(
                    **params,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


    model.fit(
        X_train,
        y_train,
    )


    validation_prediction = (
        model.predict(
            X_valid
        )
    )


    score = f1_score(
        y_valid,
        validation_prediction,
        zero_division=0,
    )


    return score


rf_study = optuna.create_study(
    direction="maximize",
    study_name="random_forest_f1",
)


rf_study.optimize(
    random_forest_objective,
    n_trials=N_TRIALS_RF,
)


rf_best_params = (
    rf_study.best_params
)


print(
    "\nBest Random Forest parameters:"
)

print(
    rf_best_params
)

print(
    f"\nBest validation F1-score: "
    f"{rf_study.best_value:.4f}"
)


# =========================================================
# SAVE RANDOM FOREST OPTUNA TRIALS
# =========================================================

rf_trials = (
    rf_study
    .trials_dataframe()
)

rf_trials.to_csv(
    RF_STUDY_FILE,
    index=False,
)


# =========================================================
# RETRAIN RANDOM FOREST ON FULL TRAINING DATA
# =========================================================

random_forest_model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor,
        ),
        (
            "classifier",
            RandomForestClassifier(
                **rf_best_params,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ]
)


random_forest_model.fit(
    X_train_full,
    y_train_full,
)


rf_metrics, rf_pred, rf_prob = (
    evaluate_model(
        random_forest_model,
        X_test,
        y_test,
    )
)


joblib.dump(
    random_forest_model,
    MODELS_DIR
    / "random_forest.joblib",
)


print(
    f"\nRandom Forest final test F1-score: "
    f"{rf_metrics['f1_score']:.4f}"
)

print(
    f"Random Forest final test ROC-AUC: "
    f"{rf_metrics['roc_auc']:.4f}"
)


# =========================================================
# CLASS IMBALANCE FOR XGBOOST
# =========================================================
#
# scale_pos_weight =
# number of slight crashes /
# number of serious/fatal crashes
# =========================================================

negative_count = int(
    (
        y_train
        == 0
    ).sum()
)

positive_count = int(
    (
        y_train
        == 1
    ).sum()
)


scale_pos_weight = (
    negative_count
    / positive_count
    if positive_count > 0
    else 1.0
)


print(
    f"\nXGBoost scale_pos_weight: "
    f"{scale_pos_weight:.3f}"
)


# =========================================================
# 3. OPTUNA XGBOOST
# =========================================================

print(
    "\n" + "=" * 70
)

print(
    "3. OPTUNA XGBOOST TUNING"
)

print(
    "=" * 70
)


def xgboost_objective(
    trial
):

    params = {

        "n_estimators":
            trial.suggest_int(
                "n_estimators",
                150,
                500,
                step=50,
            ),

        "max_depth":
            trial.suggest_int(
                "max_depth",
                3,
                8,
            ),

        "learning_rate":
            trial.suggest_float(
                "learning_rate",
                0.01,
                0.20,
                log=True,
            ),

        "subsample":
            trial.suggest_float(
                "subsample",
                0.60,
                1.00,
            ),

        "colsample_bytree":
            trial.suggest_float(
                "colsample_bytree",
                0.60,
                1.00,
            ),

        "min_child_weight":
            trial.suggest_int(
                "min_child_weight",
                1,
                10,
            ),

        "gamma":
            trial.suggest_float(
                "gamma",
                0.0,
                5.0,
            ),
    }


    model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "classifier",
                XGBClassifier(
                    **params,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    scale_pos_weight=scale_pos_weight,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    tree_method="hist",
                ),
            ),
        ]
    )


    model.fit(
        X_train,
        y_train,
    )


    validation_prediction = (
        model.predict(
            X_valid
        )
    )


    score = f1_score(
        y_valid,
        validation_prediction,
        zero_division=0,
    )


    return score


xgb_study = optuna.create_study(
    direction="maximize",
    study_name="xgboost_f1",
)


xgb_study.optimize(
    xgboost_objective,
    n_trials=N_TRIALS_XGB,
)


xgb_best_params = (
    xgb_study.best_params
)


print(
    "\nBest XGBoost parameters:"
)

print(
    xgb_best_params
)

print(
    f"\nBest validation F1-score: "
    f"{xgb_study.best_value:.4f}"
)


# =========================================================
# SAVE XGBOOST OPTUNA TRIALS
# =========================================================

xgb_trials = (
    xgb_study
    .trials_dataframe()
)

xgb_trials.to_csv(
    XGB_STUDY_FILE,
    index=False,
)


# =========================================================
# RETRAIN XGBOOST ON FULL TRAINING DATA
# =========================================================

full_negative_count = int(
    (
        y_train_full
        == 0
    ).sum()
)

full_positive_count = int(
    (
        y_train_full
        == 1
    ).sum()
)


full_scale_pos_weight = (
    full_negative_count
    / full_positive_count
    if full_positive_count > 0
    else 1.0
)


xgboost_model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor,
        ),
        (
            "classifier",
            XGBClassifier(
                **xgb_best_params,
                objective="binary:logistic",
                eval_metric="logloss",
                scale_pos_weight=full_scale_pos_weight,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                tree_method="hist",
            ),
        ),
    ]
)


xgboost_model.fit(
    X_train_full,
    y_train_full,
)


xgb_metrics, xgb_pred, xgb_prob = (
    evaluate_model(
        xgboost_model,
        X_test,
        y_test,
    )
)


joblib.dump(
    xgboost_model,
    MODELS_DIR
    / "xgboost.joblib",
)


print(
    f"\nXGBoost final test F1-score: "
    f"{xgb_metrics['f1_score']:.4f}"
)

print(
    f"XGBoost final test ROC-AUC: "
    f"{xgb_metrics['roc_auc']:.4f}"
)


# =========================================================
# FINAL PERFORMANCE TABLE
# =========================================================

performance_rows = [

    {
        "model":
            "Logistic Regression",

        "accuracy":
            logistic_metrics[
                "accuracy"
            ],

        "precision":
            logistic_metrics[
                "precision"
            ],

        "recall":
            logistic_metrics[
                "recall"
            ],

        "f1_score":
            logistic_metrics[
                "f1_score"
            ],

        "roc_auc":
            logistic_metrics[
                "roc_auc"
            ],
    },

    {
        "model":
            "Random Forest",

        "accuracy":
            rf_metrics[
                "accuracy"
            ],

        "precision":
            rf_metrics[
                "precision"
            ],

        "recall":
            rf_metrics[
                "recall"
            ],

        "f1_score":
            rf_metrics[
                "f1_score"
            ],

        "roc_auc":
            rf_metrics[
                "roc_auc"
            ],
    },

    {
        "model":
            "XGBoost",

        "accuracy":
            xgb_metrics[
                "accuracy"
            ],

        "precision":
            xgb_metrics[
                "precision"
            ],

        "recall":
            xgb_metrics[
                "recall"
            ],

        "f1_score":
            xgb_metrics[
                "f1_score"
            ],

        "roc_auc":
            xgb_metrics[
                "roc_auc"
            ],
    },
]


performance_df = pd.DataFrame(
    performance_rows
)


metric_columns = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
]


performance_df[
    metric_columns
] = (
    performance_df[
        metric_columns
    ]
    .round(4)
)


performance_df = (
    performance_df
    .sort_values(
        "f1_score",
        ascending=False,
    )
    .reset_index(
        drop=True
    )
)


performance_df.to_csv(
    RESULTS_FILE,
    index=False,
)


# =========================================================
# TEST PREDICTIONS
# =========================================================

prediction_output = pd.DataFrame(
    {
        "actual_severe_crash":
            y_test.reset_index(
                drop=True
            ),

        "logistic_prediction":
            logistic_pred,

        "logistic_probability":
            logistic_prob,

        "random_forest_prediction":
            rf_pred,

        "random_forest_probability":
            rf_prob,

        "xgboost_prediction":
            xgb_pred,

        "xgboost_probability":
            xgb_prob,
    }
)


prediction_output.to_csv(
    TEST_PREDICTIONS_FILE,
    index=False,
)


# =========================================================
# SAVE BEST HYPERPARAMETERS
# =========================================================

optuna_results = {

    "optimization_metric":
        "validation F1-score",

    "random_forest": {

        "number_of_trials":
            N_TRIALS_RF,

        "best_validation_f1":
            rf_study.best_value,

        "best_parameters":
            rf_best_params,
    },

    "xgboost": {

        "number_of_trials":
            N_TRIALS_XGB,

        "best_validation_f1":
            xgb_study.best_value,

        "best_parameters":
            xgb_best_params,
    },
}


with open(
    OPTUNA_RESULTS_FILE,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        optuna_results,
        file,
        indent=4,
    )


# =========================================================
# BEST FINAL MODEL
# =========================================================

best_model = (
    performance_df
    .iloc[0]
)


print(
    "\n" + "=" * 70
)

print(
    "FINAL MODEL PERFORMANCE"
)

print(
    "=" * 70
)


print(
    "\n"
    + performance_df.to_string(
        index=False
    )
)


print(
    f"\nBest final model by test F1-score: "
    f"{best_model['model']}"
)

print(
    f"F1-score: "
    f"{best_model['f1_score']:.4f}"
)

print(
    f"ROC-AUC: "
    f"{best_model['roc_auc']:.4f}"
)


print(
    "\n" + "=" * 70
)

print(
    "FILES SAVED"
)

print(
    "=" * 70
)


print(
    f"\nModel performance:\n"
    f"{RESULTS_FILE}"
)

print(
    f"\nTest predictions:\n"
    f"{TEST_PREDICTIONS_FILE}"
)

print(
    f"\nOptuna parameters:\n"
    f"{OPTUNA_RESULTS_FILE}"
)

print(
    f"\nRandom Forest trials:\n"
    f"{RF_STUDY_FILE}"
)

print(
    f"\nXGBoost trials:\n"
    f"{XGB_STUDY_FILE}"
)

print(
    f"\nModels saved to:\n"
    f"{MODELS_DIR}"
)

print(
    "\nModel training and Optuna tuning completed successfully."
)