#task 2 Feature Engineering (NumPy and Pandas)
import pandas as pd
import numpy as np
import logging
from pathlib import Path


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


logger = logging.getLogger(__name__)

#load the previous cleaned data set saved from pipeline.py
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "cleaned_traffic.csv"
try:
    df_clean = pd.read_csv(DATA_PATH,parse_dates=['date_time'])
    logger.info("Cleaned dataset loaded : %d rows", len(df_clean))

except (OSError,ValueError,pd.errors.ParserError):
    logger.exception("Failed to load cleaned data")
    raise

logger.info(
    "Before feature engineering: %d rows, %d columns",
    df_clean.shape[0],
    df_clean.shape[1]
)
# create a separate dataframe for ML features
df_features = df_clean.copy()

#2. Validate required columns

required_columns = [
    "holiday",
    "date_time",
    "traffic_volume",
    "weather_main",
    "weather_description",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all"
]

# Find any required columns missing from the CSV
missing_columns = []

for column in required_columns:
    if column not in df_features.columns:
        missing_columns.append(column)

if missing_columns:
    logger.error(
        "Missing required columns: %s",
        missing_columns
    )
    raise SystemExit(1)

logger.info("Required column validation successful")

# Validate important data values
if (
    df_features["date_time"].isna().any()
    or df_features["traffic_volume"].isna().any()
    or df_features["weather_main"].isna().any()
):
    logger.error(
        "Missing or invalid values in date_time, "
        "traffic_volume or weather_main"
    )
    raise SystemExit(1)

# extract time features (feature engineering )

logger.info("Starting time feature engineering")

df_features["hour"] = df_features["date_time"].dt.hour

df_features["day_of_week"] = (
        df_features["date_time"].dt.dayofweek
)
df_features["is_weekend"] = (
        df_features["day_of_week"] >= 5
).astype(int)


#cyclical hour encoding
df_features["hour_sin"] = np.sin(
        2 * np.pi * df_features["hour"] / 24
)

df_features["hour_cos"] = np.cos(
        2 * np.pi * df_features["hour"] / 24
)
df_features["day_sin"] = np.sin(
    2 * np.pi * df_features["day_of_week"] / 7
)

df_features["day_cos"] = np.cos(
    2 * np.pi * df_features["day_of_week"] / 7
)
logger.info("Time feature engineering completed")  

#weather feature engineering
logger.info("Starting weather feature engineering")

# One-hot encode weather_main
weather_encoded = pd.get_dummies(
    df_features["weather_main"],
    prefix="weather",
    dtype=int
)

df_features = pd.concat(
    [df_features, weather_encoded],
    axis=1
)

logger.info(
    "Encoded %d weather categories",
    weather_encoded.shape[1]
)

logger.debug(
    "Weather categories encoded: %s",
    weather_encoded.columns.tolist()
)

#Create derived weather indicators
df_features["is_raining"] = (
    df_features["rain_1h"] > 0
).astype(int)

df_features["is_snowing"] = (
    df_features["snow_1h"] > 0
).astype(int)

LOW_VISIBILITY = ["Fog", "Mist", "Haze"]

df_features["is_low_visibility"] = (
    df_features["weather_main"].isin(LOW_VISIBILITY)
).astype(int)

logger.debug(
    "Available weather categories: %s",
    df_features["weather_main"].unique().tolist()
)

logger.info("Created is_raining and is_snowing and is_low_visibility features")


# Traffic Congestion Target
logger.info("Creating congestion categories")

# Calculate thresholds from traffic volume distribution
q1,q2,q3 = df_features["traffic_volume"].quantile([0.25,0.5,0.75]).values


logger.debug(
    "Congestion thresholds: 25th  = %.2f, 50th = %.2f , 75th = %.2f",
    q1,q2,q3
)

# Create congestion categories
df_features["congestion_category"] = np.select(
    [
        df_features["traffic_volume"] <= q1,
        df_features["traffic_volume"] <= q2,
        df_features["traffic_volume"] <= q3 
    ],
    [
        "Low",
        "Medium",
        "High"
    ],
    default="Severe"
)

logger.info("Congestion categories created")

logger.info(
    "Congestion distribution: %s",
    df_features["congestion_category"].value_counts().to_dict()
)

# Proxy accident-risk classification
logger.info("Creating proxy accident-risk label")

SEVERE_WEATHER = [
    "Thunderstorm",
    "Snow",
    "Squall"
]

high_congestion = df_features["congestion_category"].isin(
    ["High", "Severe"]
)

risky_weather = (
    df_features["weather_main"].isin(SEVERE_WEATHER)
    | (df_features["is_low_visibility"] == 1)
)

df_features["high_risk"] = (
    high_congestion & risky_weather
).astype(int)

logger.info(
    "Proxy risk distribution: %s",
    df_features["high_risk"].value_counts().to_dict()
)

# Remove original categorical weather columns
df_features.drop(
    columns=["weather_main", "weather_description"],
    inplace=True
)
logger.info("Weather feature engineering completed")


# Numerical Feature Scaling
logger.info("Starting numerical feature scaling")

for column in ["temp", "clouds_all"]:

    min_value = df_features[column].min()
    max_value = df_features[column].max()

    logger.debug(
        "%s: Min = %.2f, Max = %.2f",
        column, min_value, max_value
    )

    if max_value > min_value:
        df_features[column + "_scaled"] = (
            (df_features[column] - min_value)
            / (max_value - min_value)
        )
    else:
        df_features[column + "_scaled"] = 0.0
        logger.warning(
            "%s has no variation; scaled values set to 0",
            column
        )

logger.info("Numerical feature scaling completed")

df_features["is_holiday"] = (
    df_features["holiday"].fillna("None").str.strip() != "None"
).astype(int)

#after featuring engineering save the dataset.
logger.info(
    "After feature engineering: %d rows, %d columns",
    df_features.shape[0],
    df_features.shape[1]
)

output_path = BASE_DIR /"data"/"traffic_features.csv"

try: 
    output_path.parent.mkdir(parents=True,exist_ok = True)
    df_features.to_csv(output_path,index=False)
    logger.info("Feature engineering dataset saved into %s with %d rows",
                output_path,
                len(df_features))

except OSError as error:
    logger.error("Failed to save feature-engineered dataset :%s", error)
    raise SystemExit(1)


