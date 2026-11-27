import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error

BASE_DIR = Path(__file__).resolve().parent
PART3_DIR = BASE_DIR.parent

VERSION_PATH = (
    PART3_DIR / "mlflow" / "model_versions.csv"
)

versions = pd.read_csv(VERSION_PATH)

# Reference MAE of the deployed model
reference_mae = float(
    versions.loc[
        versions["version"] == "v2-candidate",
        "MAE"
    ].iloc[0]
)

# Alert threshold: 50% above reference MAE
alert_threshold = reference_mae * 1.5

print(f"Reference MAE: {reference_mae:.2f}")
print(f"Alert threshold: {alert_threshold:.2f}")

# Simulated actual and predicted traffic volumes
monitoring_data = pd.DataFrame({
    "period": [
        "Normal", "Normal", "Normal", "Normal",
        "Drift", "Drift", "Drift", "Drift"
    ],
    "actual_traffic": [
        3000, 4200, 5100, 6000,
        3000, 4200, 5100, 6000
    ],
    "predicted_traffic": [
        3100, 4000, 5300, 5800,
        3700, 3500, 5900, 5200
    ]
})

results = []

for period, group in monitoring_data.groupby("period"):

    current_mae = mean_absolute_error(
        group["actual_traffic"],
        group["predicted_traffic"]
    )

    status = (
        "ALERT - Requires investigation"
        if current_mae > alert_threshold
        else "PASS - Normal"
    )

    results.append({
        "period": period,
        "MAE": round(current_mae, 2),
        "threshold": round(alert_threshold, 2),
        "status": status
    })

results_df = pd.DataFrame(results)

print("\nMODEL MONITORING RESULTS")
print(results_df.to_string(index=False))

results_df.to_csv(
    BASE_DIR / "monitoring_results.csv",
    index=False
)