import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PART3_DIR = BASE_DIR.parent

RESULTS_PATH = PART3_DIR / "outputs" / "regression_results.csv"
VERSION_PATH = BASE_DIR / "model_versions.csv"

# Load actual model evaluation results
df = pd.read_csv(RESULTS_PATH)

df = df.rename(columns={
    "Model": "model",
    "R-Squared": "R2"
})

# Assign version labels
version_mapping = {
    "Linear Regression": "v1-baseline",
    "Random Forest Regressor": "v2-candidate"
}

df["version"] = df["model"].map(version_mapping)

# Assign model status
df["status"] = "Evaluated"
df.loc[
    df["version"] == "v1-baseline", "status"
] = "Baseline"

# Select best-performing model
best_index = df["MAE"].idxmin()

df.loc[best_index, "status"] = "Deployment Candidate"

# Arrange columns
df = df[
    ["version", "model", "MAE", "R2", "status"]
]

# Save model version comparison
df.to_csv(VERSION_PATH, index=False)

print("\nMODEL VERSION COMPARISON")
print(df.to_string(index=False))

best_model = df.loc[best_index]

print("\nRecommended model for deployment:")
print(best_model["model"])
print("Version:", best_model["version"])
print("MAE:", best_model["MAE"])

print("\nVersion comparison saved to:", VERSION_PATH)