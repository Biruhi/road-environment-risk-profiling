# 🚧 Explainable Machine Learning for Road Environment Risk Profiling Using UK STATS19 Data

> A transportation-safety project that uses explainable machine learning to identify and rank road-environment conditions associated with Serious/Fatal collision severity.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![STATS19](https://img.shields.io/badge/Data-UK%20STATS19-green)
![Machine Learning](https://img.shields.io/badge/ML-Logistic%20Regression%20%7C%20Random%20Forest%20%7C%20XGBoost-orange)
![Optuna](https://img.shields.io/badge/Tuning-Optuna-purple)
![SHAP](https://img.shields.io/badge/XAI-SHAP-red)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-brightgreen)

---

## 🌐 Live Dashboard

Explore the interactive Streamlit dashboard:

**https://road-environment-risk-profiling.streamlit.app/**

---

## 📌 Project Overview

This project investigates how road, junction, traffic, and environmental conditions are associated with the probability that a recorded road collision results in a **Serious or Fatal outcome rather than a Slight outcome**.

The project combines:

- UK STATS19 road collision data
- Stratified random sampling
- Official Department for Transport STATS19 category labels
- Exploratory road-safety analysis
- Logistic Regression
- Random Forest
- XGBoost
- Optuna hyperparameter optimization
- SHAP explainability
- Road-environment severity-risk profiling
- Interactive Streamlit visualization

The main objective is not only to classify collision severity, but also to convert machine-learning outputs into **interpretable road-environment profiles** that can support transportation-safety analysis and prioritization.

---

## 🎯 Project Objectives

The project aims to:

1. Prepare a reproducible analytical sample from the UK STATS19 collision dataset.
2. Preserve the original Serious/Fatal versus Slight severity distribution using stratified random sampling.
3. Remove unknown, missing, and uninterpretable categories without artificial imputation.
4. Use official DfT STATS19 labels in all human-readable outputs.
5. Examine how collision severity varies across road and environmental conditions.
6. Train and compare Logistic Regression, Random Forest, and XGBoost classifiers.
7. Optimize Random Forest and XGBoost using Optuna.
8. Evaluate models using an untouched final test set.
9. Explain the strongest tree-based model using SHAP.
10. Construct interpretable road-environment severity-risk profiles.
11. Present the results through figures, tables, and an interactive Streamlit dashboard.

---

## ❓ Research Questions

### RQ1
**Which road and environmental factors are most important for distinguishing Serious/Fatal collisions from Slight collisions?**

### RQ2
**How do major road and environmental conditions influence model predictions of Serious/Fatal collision severity?**

### RQ3
**Which combinations of road and environmental conditions form the highest-ranked severity-risk profiles?**

### RQ4
**How can explainable machine learning support practical road-safety prioritization and decision support?**

---

## 📊 Dataset

The project uses the UK Department for Transport **STATS19 road collision dataset**.

The complete source dataset contains more than **500,000 collision records** and includes information on:

- Collision severity
- Speed limit
- Number of vehicles
- Road class
- Road type
- Junction detail
- Junction control
- Pedestrian crossing facilities
- Light conditions
- Weather conditions
- Road surface conditions
- Special conditions at site
- Carriageway hazards
- Urban/rural area

---

## 🔬 Data and Sampling Methodology

The complete STATS19 source dataset contains more than **500,000 collision observations**.

Because this project includes repeated ensemble-model fitting, Optuna hyperparameter optimization, and SHAP explainability analysis, processing the complete dataset would substantially increase computational time.

To maintain computational efficiency while preserving the original collision-severity distribution, a **stratified random sample of 10,000 collision records** was selected.

The sampling procedure uses a fixed random seed:

`random_state = 42`

This makes the working sample reproducible.

The binary modeling target is defined as:

- **0 = Slight collision**
- **1 = Serious/Fatal collision**

The 10,000 observations are sampled using **stratification on the binary severity target**.

This ensures that the proportion of Slight and Serious/Fatal collisions in the working dataset remains approximately consistent with the complete source dataset.

### Sampling workflow

Full STATS19 dataset (>500,000 collisions)  
↓  
Create binary collision-severity target  
↓  
Stratified random sampling by severity  
↓  
Reproducible 10,000-record working sample  
↓  
Data cleaning  
↓  
Official DfT labeling  
↓  
Exploratory analysis  
↓  
Machine-learning modeling  
↓  
Optuna optimization  
↓  
SHAP explainability  
↓  
Road-environment severity-risk profiling  

The working dataset was **not created by simply taking the first 10,000 records**.

Instead, stratified random sampling was used to reduce computational requirements while preserving the target-class distribution.

The main computationally demanding stages include:

- Repeated Random Forest training
- Repeated XGBoost training
- Optuna hyperparameter optimization
- SHAP value computation
- Model evaluation
- Risk-profile generation
- Figure generation

This approach provides a computationally manageable and reproducible machine-learning workflow while retaining a sufficiently large analytical sample.

---

## 🧹 Data Cleaning

The analysis follows a complete-case cleaning strategy.

Unknown, missing, and uninterpretable categories are removed rather than artificially imputed.

No mean, median, mode, or categorical-mode imputation is used.

The cleaning rule is:

Known valid category  
↓  
**Keep**

Unknown / missing category  
↓  
**Remove**

Invalid numerical value  
↓  
**Remove**

Imputation  
↓  
**None**

This is particularly important for road-safety interpretation because assigning an unknown road or environmental condition to the most common category could introduce artificial information into the model.

---

## 🏷️ Official STATS19 Labels

Raw STATS19 variables are often represented by numeric category codes.

Numeric codes may be used internally during modeling, but all human-readable outputs use **official Department for Transport STATS19 category labels**.

This applies to:

- Tables
- Figures
- Figure labels
- SHAP interpretation
- Risk profiles
- Streamlit dashboard
- Written interpretation

For example:

`road_type = 6`

is displayed as:

**Road type: Single carriageway**

Similarly:

`light_conditions = 4`

is displayed as:

**Light conditions: Darkness - lights lit**

A centralized label-management file is used:

`src/stats19_labels.py`

This ensures consistency across all analyses and outputs.

---

## 🎯 Modeling Target

The original STATS19 collision-severity categories are:

- Fatal
- Serious
- Slight

For binary modeling:

**Fatal + Serious → 1 = Serious/Fatal**  
**Slight → 0 = Slight**

The project therefore addresses the classification problem:

**Serious/Fatal vs Slight collision severity**

---

## 🛣️ Predictor Variables

The analysis uses the following groups of predictors.

### Traffic Context

- Speed limit
- Number of vehicles involved

### Road Characteristics

- First road class
- Road type

### Junction Characteristics

- Junction detail
- Junction control
- Pedestrian crossing facilities

### Environmental Conditions

- Light conditions
- Weather conditions
- Road surface conditions

### Site Conditions

- Special conditions at site
- Carriageway hazards

### Area Context

- Urban/rural area

Variables that directly encode or derive from collision severity are excluded from the predictors to avoid **target leakage**.

---

## 🔬 Complete Analysis Workflow

UK STATS19 Collision Data  
↓  
Stratified 10,000-Record Sample  
↓  
Data Cleaning  
↓  
Official DfT Labeling  
↓  
Exploratory Road-Environment Analysis  
↓  
Logistic Regression Baseline  
↓  
Optuna-Tuned Random Forest  
↓  
Optuna-Tuned XGBoost  
↓  
Final Test-Set Evaluation  
↓  
SHAP Explainability  
↓  
Road-Environment Severity-Risk Profiles  
↓  
Final Figures and Tables  
↓  
Interactive Streamlit Dashboard  

---

## 📈 Exploratory Analysis

The exploratory stage examines observed Serious/Fatal collision rates across important road and environmental conditions.

The analysis includes:

1. Collision severity distribution
2. Severity by speed limit
3. Severity by road type
4. Severity by light conditions
5. Severity by weather conditions
6. Severity by road surface conditions
7. Severity by urban/rural area
8. Severity by first road class
9. Severity by junction detail
10. Severity by number of vehicles

All categorical figures use readable official STATS19 labels rather than unexplained numeric category codes.

---

## 🤖 Machine Learning Models

Three classification models are compared.

### 1. Logistic Regression

Logistic Regression is used as the baseline classifier.

It provides a conventional reference against which the nonlinear ensemble methods can be compared.

### 2. Random Forest

Random Forest is used to capture nonlinear relationships and interactions among road and environmental conditions.

Its hyperparameters are optimized using **Optuna**.

### 3. XGBoost

XGBoost is used as a gradient-boosted tree classifier capable of learning complex nonlinear relationships.

Its hyperparameters are also optimized using **Optuna**.

---

## ⚙️ Optuna Hyperparameter Optimization

Optuna is used to tune both Random Forest and XGBoost.

The optimization objective is:

**Maximize validation F1-score**

F1-score is emphasized because the Serious/Fatal class is less common than the Slight class and a balance between precision and recall is important.

The default workflow uses:

- **30 Optuna trials for Random Forest**
- **30 Optuna trials for XGBoost**

### Random Forest Parameters Optimized

- Number of estimators
- Maximum tree depth
- Minimum samples split
- Minimum samples per leaf
- Maximum number of features

### XGBoost Parameters Optimized

- Number of estimators
- Maximum tree depth
- Learning rate
- Subsample ratio
- Column-sampling ratio
- Minimum child weight
- Gamma

---

## 🧪 Train / Validation / Test Strategy

The final test dataset is kept separate from the hyperparameter-optimization process.

The workflow is approximately:

10,000-record analytical sample  
↓  
80% development data + 20% untouched test data  
↓  
Development data split into training + validation  
↓  
Optuna tuning using validation F1-score  
↓  
Best hyperparameters selected  
↓  
Best models retrained on full development data  
↓  
Final evaluation on untouched test data  

This design prevents the final test dataset from influencing hyperparameter selection.

---

## 📊 Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrices
- ROC curves

Particular attention is given to:

- **Recall for Serious/Fatal collisions**
- **F1-score**
- **ROC-AUC**

Accuracy alone is not treated as sufficient because the binary target is not perfectly balanced.

---

## 🔍 Explainable Machine Learning with SHAP

SHAP is used to explain the strongest-performing tree-based classifier.

The SHAP analysis includes:

- Global feature importance
- SHAP summary plot
- Individual one-hot encoded category importance
- Aggregated importance by original road/environment variable

Machine-readable encoded feature names are translated back into official human-readable STATS19 labels.

For example:

`road_type_6`

is displayed as:

**Road type: Single carriageway**

This allows machine-learning outputs to be interpreted directly in transportation-safety terms.

SHAP values are used to explain the model's predictions and should not be interpreted as causal effects.

---

## 🧩 Road-Environment Severity-Risk Profiling

A central component of the project is the construction of interpretable road-environment profiles.

A profile combines:

- Speed limit
- Road type
- Light conditions
- Road surface conditions
- Urban/rural context

Example:

**Speed limit:** 60 mph  
**Road type:** Single carriageway  
**Light conditions:** Darkness - no lighting  
**Road surface:** Wet or damp  
**Area:** Rural  

For each profile, the analysis calculates:

- Collision count
- Number of Serious/Fatal collisions
- Observed Serious/Fatal collision rate
- Mean model-predicted Serious/Fatal score/probability
- Median model-predicted score/probability
- Relative profile ranking

---

## 📏 Minimum Profile Size

Very small road-environment combinations can produce unstable severity percentages.

Therefore, a profile must contain at least:

**30 recorded collisions**

before it is included in the final risk-profile ranking.

This reduces the chance that a profile is classified as unusually high simply because it contains only a few observations.

---

## 🏆 Relative Profile Ranking

Profiles are ranked using the model-derived Serious/Fatal prediction measure together with observed severity information.

Relative profile groups include:

- Lower
- Moderate
- High
- Highest

These categories are relative to the profiles contained in the analytical dataset.

They are **not universal road-safety thresholds**.

---

## ⚠️ Important Interpretation

STATS19 is a database of **recorded road collisions**.

Therefore, this project does **not** estimate the probability that a collision will occur on a given road.

Instead, it estimates and explains:

> **The likelihood or model score associated with a recorded collision being Serious/Fatal rather than Slight, conditional on a collision already having occurred.**

Accordingly, terms such as "risk profile" in this repository refer to **collision-severity risk among recorded collisions**, not collision-occurrence risk.

---

## 📊 Generated Outputs

The workflow produces multiple groups of outputs.

### Data Outputs

- 10,000-record stratified sample
- Clean analytical dataset
- Data-cleaning summary

### Exploratory Outputs

- Severity-rate tables
- Road-environment exploratory figures

### Model Outputs

- Logistic Regression model
- Random Forest model
- XGBoost model
- Model-performance table
- Final test predictions

### Optuna Outputs

- Best hyperparameters
- Random Forest trial history
- XGBoost trial history
- Optimization-history figures

### Explainability Outputs

- SHAP feature importance
- Aggregated SHAP variable importance
- SHAP summary plots

### Risk-Profile Outputs

- Full retained profile table
- Top-ranked profiles
- Severity-risk summaries by:
  - Speed limit
  - Road type
  - Light conditions
  - Road surface conditions
  - Urban/rural area

---

## 📁 Repository Structure

road-environment-risk-profiling/  
│  
├── README.md  
├── requirements.txt  
├── .gitignore  
├── app.py  
├── run_all.py  
│  
├── src/  
│   ├── data_preparation.py  
│   ├── clean_data.py  
│   ├── exploratory_analysis.py  
│   ├── train_models.py  
│   ├── evaluate_models.py  
│   ├── shap_analysis.py  
│   ├── risk_profiles.py  
│   ├── generate_figures.py  
│   └── stats19_labels.py  
│  
├── data/  
│   ├── stats19_road_environment_10000.csv  
│   └── stats19_road_environment_clean.csv  
│  
├── models/  
│   ├── logistic_regression.joblib  
│   ├── random_forest.joblib  
│   └── xgboost.joblib  
│  
├── results/  
│   ├── data_cleaning_summary.csv  
│   ├── exploratory_risk_summary.csv  
│   ├── model_performance.csv  
│   ├── test_predictions.csv  
│   ├── optuna_best_parameters.json  
│   ├── optuna_random_forest_trials.csv  
│   ├── optuna_xgboost_trials.csv  
│   ├── best_model_summary.csv  
│   ├── shap_feature_importance.csv  
│   ├── shap_variable_importance.csv  
│   ├── road_environment_risk_profiles.csv  
│   ├── top_road_environment_risk_profiles.csv  
│   ├── risk_by_speed_limit.csv  
│   ├── risk_by_urban_rural.csv  
│   ├── risk_by_light_conditions.csv  
│   ├── risk_by_road_surface.csv  
│   └── risk_by_road_type.csv  
│  
└── figures/  
    └── generated PNG figures  

---

## ▶️ Run the Complete Project

From the project root:

`python run_all.py`

The complete pipeline executes:

Data Preparation  
↓  
Data Cleaning and Official Labeling  
↓  
Exploratory Analysis  
↓  
Machine-Learning Training  
↓  
Optuna Optimization  
↓  
Model Evaluation  
↓  
SHAP Explainability  
↓  
Road-Environment Profiling  
↓  
Final Figure Generation  

---

## 📦 Installation

Clone the repository:

`git clone https://github.com/Biruhi/road-environment-risk-profiling.git`

Enter the project directory:

`cd road-environment-risk-profiling`

Install the required Python packages:

`pip install -r requirements.txt`

---

## 📦 Python Requirements

The project uses:

- pandas
- numpy
- matplotlib
- scikit-learn
- xgboost
- optuna
- joblib
- shap
- streamlit

---

## 🌐 Run the Streamlit Dashboard Locally

Run:

`streamlit run app.py`

The dashboard provides interactive access to:

- Project methodology
- Exploratory road-safety patterns
- Model-performance results
- Optuna-tuned model comparison
- SHAP explainability
- Highest-ranked road-environment profiles
- Severity-risk summaries by major road and environmental conditions

---

## 🌍 Online Deployment

The project is deployed using **Streamlit Community Cloud**.

### Live Application

**https://road-environment-risk-profiling.streamlit.app/**

### GitHub Repository

**https://github.com/Biruhi/road-environment-risk-profiling**

---

## ⚠️ Scope and Limitations

The analysis uses a **stratified random sample of 10,000 collision records** rather than the complete STATS19 dataset.

This decision was made primarily to keep:

- Random Forest fitting
- XGBoost fitting
- Optuna hyperparameter optimization
- SHAP computation
- Repeated model evaluation

computationally manageable.

Although stratification preserves the overall Serious/Fatal versus Slight target distribution, results may differ from models trained on the complete dataset.

The identified profiles should therefore be interpreted as findings from the sampled analytical dataset rather than exact population-level estimates for every collision in the complete STATS19 database.

Unknown or missing categories are removed rather than imputed. This complete-case strategy improves interpretability but can reduce the available sample and potentially introduce selection effects if missingness is systematic.

The project also uses collision records rather than traffic-exposure or non-collision observations. Consequently, the model does not estimate collision-occurrence probability.

SHAP explanations describe model behavior and associations and should not be interpreted as causal relationships.

---

## 🔭 Future Improvements

Potential future extensions include:

- Training on the complete STATS19 dataset
- Repeated stratified sampling
- Repeated cross-validation
- Probability calibration
- Calibration-curve evaluation
- Brier-score assessment
- Out-of-fold risk-profile predictions
- Temporal validation
- Year-specific model validation
- Urban versus rural model comparison
- Interaction-specific SHAP analysis
- Traffic-volume exposure integration
- Spatial road-safety analysis
- Geographic hotspot analysis
- Road-network characteristics
- Causal road-safety analysis
- External validation using another collision dataset

---

## 🎓 Project Relevance

This project demonstrates the integration of:

Transportation Safety  
↓  
Data Processing  
↓  
Statistical Sampling  
↓  
Machine Learning  
↓  
Hyperparameter Optimization  
↓  
Explainable Artificial Intelligence  
↓  
Road-Environment Profiling  
↓  
Transportation Decision Support  

It demonstrates how machine learning can move beyond predictive performance toward transparent and interpretable transportation-safety analysis.

---

## 📌 Main Takeaway

> **This project combines stratified sampling, machine learning, Optuna optimization, SHAP explainability, and road-environment profiling to identify conditions associated with Serious/Fatal outcomes among recorded UK STATS19 collisions.**

---

## 👤 Author

**Biruhi Tesfaye Abeje**

Transportation Engineering | Traffic Safety | Machine Learning | Explainable AI | Transportation Data Analytics

---

## 🔗 Project Links

**Live Streamlit Dashboard:**  
https://road-environment-risk-profiling.streamlit.app/

**GitHub Repository:**  
https://github.com/Biruhi/road-environment-risk-profiling
