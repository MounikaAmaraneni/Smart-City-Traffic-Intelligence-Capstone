import pandas as pd
import numpy as np
import logging 
import os
from pathlib import Path
import logging



#current directory
BASE_DIR = Path(__file__).resolve().parent

#parent directory
ROOT_DIR = BASE_DIR.parent

INPUT_PATH = (
    ROOT_DIR / "Metro_Interstate_Traffic_Volume.csv"
)

OUTPUT_PATH = (
    BASE_DIR / "data" / "cleaned_traffic.csv"
)

LOG_PATH = BASE_DIR/ "pipeline.log"


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_PATH,
            mode="w",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ],
    force=True
)
logger = logging.getLogger(__name__)
#1. load the date from csv
try: 
    logger.info("Starting traffic data loading") 
    with open(INPUT_PATH,"r",encoding="utf-8") as file:
        df = pd.read_csv(file)
    logger.info("csv file loaded successfully")
    logger.info("successfully loaded %d rows and %d columns" ,df.shape[0], df.shape[1])

except (OSError, UnicodeError, pd.errors.ParserError):
    logger.error("Failed to load traffic dataset",
    exc_info = True
    )
    raise SystemExit(1)


#2. validate the data
#define expected columsn from the csv file 
expected_columns = ["holiday","temp", "rain_1h","snow_1h","clouds_all",
"weather_main","weather_description","date_time","traffic_volume"]

logger.info("Validating dataset schema")
#check for any missing columns by comparing the expected columns and the loaded dataframe columns
missing_columns = set(expected_columns) - set(df.columns)
if missing_columns:
    logger.error("Missing columns: %s", sorted(missing_columns))
    raise ValueError(
        f"Schema validation failed. Missing: {sorted(missing_columns)}"
    )
logger.info("Schema validation passed")

#3. clean the data
df_clean = df.copy()
logger.info("start data cleaning")
logger.info("Original records %d:" , len(df_clean))

categorical_columns = [
    "holiday",
    "weather_main",
    "weather_description"
]
original_categories = df_clean[
    categorical_columns
].copy()

for col in categorical_columns:
    df_clean[col] = (
        df_clean[col]
        .astype("string")
        .str.strip()
        .str.lower()
    )
modified_rows = (
    original_categories.fillna("<missing>")
    != df_clean[categorical_columns].fillna("<missing>")
).any(axis=1).sum()

if modified_rows > 0:
    logger.warning(
        "Modified %d rows to standardise categorical values",
        modified_rows
    )
else:
    logger.info("No categorical standardisation required")

# Standardise known weather categories
df_clean["weather_main"] = (
    df_clean["weather_main"]
    .str.title()
)

# Standardise holiday names
df_clean["holiday"] = (
    df_clean["holiday"]
    .str.title()
)


df_clean["date_time"] = pd.to_datetime(
    df_clean["date_time"],
    errors="coerce"
)
#
invalid_dates = df_clean["date_time"].isna().sum()

if invalid_dates > 0:
    logger.warning(
        "Dropping %d rows due to invalid date/time",
        invalid_dates
    )

    df_clean = df_clean.dropna(
        subset=["date_time"]
    )

logger.info("Date/time validation completed")

#identify and remove duplicate rows

duplicate_count = df_clean.duplicated().sum()

if duplicate_count > 0:
    df_clean = df_clean.drop_duplicates().copy()
    logger.info(
        "Duplicate rows identified: %d",
        duplicate_count
)
else:
    logger.info("No duplicate rows found")

logger.info(
    "Records after duplicate removal: %d",
    len(df_clean)
)

#detect impossible temperature values 
df_clean["temp"] = pd.to_numeric(
    df_clean["temp"],
    errors="coerce"
)

invalid_temp = (
    (df_clean["temp"] <= 0) |
    (df_clean["temp"].isna())
)

logger.warning(
    "Invalid temperature readings: %d",
    invalid_temp.sum()
)

#detect impossible rainfall values 

df_clean["rain_1h"] = pd.to_numeric(
    df_clean["rain_1h"],
    errors="coerce"
)

invalid_rain = (
    (df_clean["rain_1h"] < 0) |
    (df_clean["rain_1h"] > 9000) |
    (df_clean["rain_1h"].isna())
)

logger.warning(
    "Invalid rainfall readings: %d",
    invalid_rain.sum()
)


#replace invalid or outliers with median
# Calculate median from valid temperature readings
temp_median = df_clean.loc[
    ~invalid_temp, "temp"
].median()

# Calculate median from valid rainfall readings
# Replace invalid readings using monthly medians

for column, invalid_mask in [
    ("temp", invalid_temp),
    ("rain_1h", invalid_rain)
]:
    valid_median = df_clean.loc[
        ~invalid_mask, column
    ].median()

    if pd.isna(valid_median):
        logger.error(
            "Cannot impute %s: no valid readings",
            column
        )
        raise SystemExit(1)

    for month in range(1, 13):

        month_mask = (
            df_clean["date_time"].dt.month == month
        )

        affected = month_mask & invalid_mask
        affected_count = affected.sum()

        if affected_count == 0:
            continue

        monthly_median = df_clean.loc[
            month_mask & ~invalid_mask, column
        ].median()

        # Fallback if no valid monthly readings
        if pd.isna(monthly_median):
            monthly_median = valid_median
            logger.warning(
                "No valid monthly median for %s "
                "in month %d; using global median",
                column, month
            )

        df_clean.loc[
            affected, column
        ] = monthly_median

        logger.warning(
            "Imputed %d rows in %s for month %d "
            "due to invalid sensor readings",
            affected_count, column, month
        )

        logger.debug(
            "Median used: %.2f",
            monthly_median
        )

#verify the cleaned data 
logger.info("Validating cleaned dataset")

assert df_clean["date_time"].notna().all()
assert not df_clean.duplicated().any()
assert df_clean["temp"].gt(0).all()
assert df_clean["rain_1h"].between(0, 9000).all()

logger.info("Data cleaning validation passed")

# Check missing values
# Check duplicates
logger.info("Duplicate rows: %d", df.duplicated().sum())

# Check numerical statistics
logger.info("Dataset preview:\n%s", df.head())
logger.info("Dataset statistics:\n%s", df.describe())
logger.info("Missing values:\n%s", df.isnull().sum())

# Check categorical values
for col in ["holiday", "weather_main", "weather_description"]:
    logger.info((df[col].value_counts(dropna=False))) 

#save the cleaned dataset to reuse for feature engineering


try: 
    OUTPUT_PATH.parent.mkdir(parents=True,exist_ok = True)
    df_clean.to_csv(OUTPUT_PATH,index=False)
    logger.info("Cleaned dataset saved into %s with %d rows",
                OUTPUT_PATH,
                len(df_clean))

except OSError:
    logger.exception("Failed to save cleaned dataset")
    raise SystemExit(1)