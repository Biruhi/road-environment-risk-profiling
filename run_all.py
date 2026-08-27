from pathlib import Path
import subprocess
import sys


# =========================================================
# PROJECT ROOT
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent


# =========================================================
# WORKFLOW SCRIPTS
# =========================================================

SCRIPTS = [
    "src/data_preparation.py",
    "src/clean_data.py",
    "src/exploratory_analysis.py",
    "src/train_models.py",
    "src/evaluate_models.py",
    "src/shap_analysis.py",
    "src/risk_profiles.py",
    "src/generate_figures.py",
]


# =========================================================
# RUN WORKFLOW
# =========================================================

print("=" * 72)
print("ROAD-ENVIRONMENT RISK PROFILING")
print("COMPLETE WORKFLOW")
print("=" * 72)


for i, script in enumerate(
    SCRIPTS,
    start=1,
):

    script_path = (
        PROJECT_ROOT
        / script
    )

    print()
    print("-" * 72)

    print(
        f"STEP {i}/{len(SCRIPTS)}"
    )

    print(
        f"Running: {script}"
    )

    print("-" * 72)


    if not script_path.exists():

        print()
        print(
            f"ERROR: Script not found:\n"
            f"{script_path}"
        )

        sys.exit(1)


    result = subprocess.run(
        [
            sys.executable,
            str(script_path),
        ],
        cwd=PROJECT_ROOT,
    )


    if result.returncode != 0:

        print()
        print("=" * 72)

        print(
            f"ERROR: {script} failed."
        )

        print(
            "Workflow stopped."
        )

        print("=" * 72)

        sys.exit(
            result.returncode
        )


    print()
    print(
        f"Completed: {script}"
    )


# =========================================================
# FINISHED
# =========================================================

print()
print("=" * 72)
print("ALL ANALYSIS STEPS COMPLETED SUCCESSFULLY")
print("=" * 72)

print()
print("Completed workflow:")

print(
    """
1. Create stratified 10,000-row STATS19 sample
2. Clean data and apply official DfT labels
3. Exploratory road-environment analysis
4. Logistic Regression baseline
5. Optuna-tuned Random Forest
6. Optuna-tuned XGBoost
7. Final model evaluation
8. SHAP explainability analysis
9. Road-environment risk profiling
10. Final figure generation
"""
)

print(
    f"Data folder:\n"
    f"{PROJECT_ROOT / 'data'}"
)

print(
    f"\nResults folder:\n"
    f"{PROJECT_ROOT / 'results'}"
)

print(
    f"\nFigures folder:\n"
    f"{PROJECT_ROOT / 'figures'}"
)

print(
    f"\nModels folder:\n"
    f"{PROJECT_ROOT / 'models'}"
)

print()
print("Done.")