#Unsupervised learning models 
#1. using K means clustering

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__) 
#using cleaned_traffic data instead of featured as the former has original weather conditions.

BASE_DIR = Path(__file__).resolve().parent
PART3_DIR = BASE_DIR.parent
ROOT_DIR = PART3_DIR.parent
DATA_PATH = ROOT_DIR / "data" / "cleaned_traffic.csv"

OUTPUT_DIR = PART3_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH, parse_dates=["date_time"])
logger.info("Loaded %d traffic observations", len(df))

# Create time features
df["hour"] = df["date_time"].dt.hour
df["is_weekend"] = (df["date_time"].dt.dayofweek >= 5).astype(int)

# Cyclical hour encoding
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

# Weather severity: project-defined categories
severity_map = {
    "Clear": 0,
    "Clouds": 0,
    "Mist": 1,
    "Haze": 1,
    "Fog": 1,
    "Smoke": 1,
    "Drizzle": 1,
    "Rain": 2,
    "Snow": 2,
    "Thunderstorm": 3,
    "Squall": 3
}

df["weather_severity"] = df["weather_main"].map(severity_map)

if df["weather_severity"].isna().any():
    logger.error("Unknown or missing weather categories detected")
    raise SystemExit(1)

# Select clustering variables
cluster_features = [
    "hour_sin",
    "hour_cos",
    "weather_severity",
    "traffic_volume"
]

X = df[cluster_features]

if X.isna().any().any():
    logger.error("Missing values in clustering features")
    raise SystemExit(1)
# Standardize features because their scales differ
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Compare K values
# Silhouette scoring uses a sample to keep computation manageable
scores = {}

for k in range(2, 7):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    ) 
    labels = model.fit_predict(X_scaled)

    score = silhouette_score(
        X_scaled,
        labels,
        sample_size=min(5000, len(X_scaled)),
        random_state=42
    )

    scores[k] = score
    logger.info("K=%d, Silhouette Score=%.4f", k, score)

best_k = max(scores, key=scores.get)
logger.info("Selected K=%d", best_k)

# Train final model
kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["cluster"] = kmeans.fit_predict(X_scaled) 

# Interpret cluster characteristics
summary = df.groupby("cluster").agg(
    records=("traffic_volume", "size"),
    dominant_hour=("hour", lambda x: x.mode().iloc[0]),    
    #average_hour=("hour", "mean"),
    average_traffic=("traffic_volume", "mean"),
    average_weather_severity=("weather_severity", "mean"),
    dominant_weather=("weather_main", lambda x: x.mode().iloc[0]),
    weekend_percentage=("is_weekend", "mean")
)

summary["weekend_percentage"] *= 100

print("\n===== K-MEANS CLUSTER SUMMARY =====")
print(summary.round(2).to_string())

# Save results
output_path = OUTPUT_DIR/ "traffic_clusters.csv"
df.to_csv(output_path, index=False)

summary.round(2).to_csv(
    OUTPUT_DIR / "cluster_summary.csv"
)


logger.info("Cluster results saved to %s", output_path) 


#2. using associate rule mining 

#Association Rule Mining
# ------------------------------------------


from mlxtend.frequent_patterns import apriori, association_rules
logger.info("Starting association rule mining")

# Create time-of-day categories
df["time_period"] = pd.cut(
    df["hour"],
    bins=[-1, 5, 11, 16, 20, 23],
    labels=["Night", "Morning", "Afternoon", "Evening", "LateNight"]
)

df["day_type"] = np.where(
    df["is_weekend"] == 1,
    "Weekend",
    "Weekday"
)

# Create congestion categories using quartiles
q1, q2, q3 = df["traffic_volume"].quantile(
    [0.25, 0.50, 0.75]
).values

df["congestion_category"] = np.select(
    [
        df["traffic_volume"] <= q1,
        df["traffic_volume"] <= q2,
        df["traffic_volume"] <= q3
    ],
    ["Low", "Medium", "High"],
    default="Severe"
)

# Prepare categorical transactions
transactions = pd.DataFrame({
    "Time": "Time=" + df["time_period"].astype(str),
    "Day": "Day=" + df["day_type"],
    "Weather": "Weather=" + df["weather_main"],
    "Congestion": "Congestion=" + df["congestion_category"]
})

# Convert transactions into one-hot encoded items
basket = pd.get_dummies(transactions, dtype=bool)

logger.info("Created association-rule transaction basket")

# Discover frequent itemsets
frequent_itemsets = apriori(
    basket,
    min_support=0.02,
    use_colnames=True
)

# Mine rules
rules = association_rules(
    frequent_itemsets,
    metric="confidence",
    min_threshold=0.3
)

# Keep rules where consequent is exactly one congestion level
def is_congestion_rule(consequents):
    return (
        len(consequents) == 1
        and next(iter(consequents)).startswith("Congestion_")
    )

rules = rules[
    rules["consequents"].apply(is_congestion_rule)
].copy()

# Only time, day and weather conditions on left side
rules = rules[
    rules["antecedents"].apply(
        lambda items: all(
            item.startswith(("Time_", "Day_", "Weather_"))
            for item in items
        )
    )
].copy()

rules = rules.sort_values(
    by=["lift", "confidence"],
    ascending=False
)

print("\n===== TOP 10 ASSOCIATION RULES =====")

if rules.empty:
    print("No rules found. Try reducing min_support or confidence.")
else:
    for _, rule in rules.head(10).iterrows():

        conditions = ", ".join(sorted(rule["antecedents"]))
        outcome = ", ".join(sorted(rule["consequents"]))

        print(f"\nIF {conditions}")
        print(f"THEN {outcome}")
        print(f"Support: {rule['support']:.3f}")
        print(f"Confidence: {rule['confidence']:.3f}")
        print(f"Lift: {rule['lift']:.3f}")

    rules.to_csv(
    OUTPUT_DIR / "traffic_association_rules.csv",
    index=False
)

    rules.head(10).to_csv(
    OUTPUT_DIR / "top_10_association_rules.csv",
    index=False
)

logger.info("Association rule mining completed")



