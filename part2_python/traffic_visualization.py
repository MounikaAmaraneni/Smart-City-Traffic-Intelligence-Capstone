from pathlib import Path
import logging
import pandas as pd
import matplotlib.pyplot as plt

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

# File paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "cleaned_traffic.csv"
OUTPUT_DIR = BASE_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load cleaned dataset
try:
    df = pd.read_csv(DATA_PATH, parse_dates=["date_time"])
    logger.info("Loaded dataset: %d rows", len(df))
except (OSError, ValueError, pd.errors.ParserError):
    logger.exception("Failed to load cleaned dataset")
    raise

# Create time columns if they do not exist
df["hour"] = df["date_time"].dt.hour
df["is_weekend"] = (df["date_time"].dt.dayofweek >= 5)


# Helper function: Save figures and log success
def save_figure(filename):
    file_path = OUTPUT_DIR / filename

    plt.tight_layout()
    plt.savefig(file_path, dpi=300, bbox_inches="tight")
    logger.info("Figure successfully saved: %s", file_path)

    plt.close()



# Chart 1: Average Traffic Volume by Hour
hourly_traffic = df.groupby("hour")["traffic_volume"].mean()

plt.figure(figsize=(10, 5))
plt.plot(
    hourly_traffic.index,
    hourly_traffic.values,
    marker="o"
)
for hour, volume in hourly_traffic.items():
    plt.annotate(
        f"{volume:,.0f}",
        (hour, volume),
        textcoords="offset points",
        xytext=(0, 8),
        ha="center",
        fontsize=8
    )
plt.title("Average Traffic Volume by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Average Traffic Volume")
plt.xticks(range(0, 24))
plt.grid(alpha=0.3)

save_figure("traffic_by_hour.png")


# Chart 2: Weekday vs Weekend Traffic

weekend_traffic = df.groupby("is_weekend")["traffic_volume"].mean()

fig, ax = plt.subplots(figsize=(7, 5))

bars = ax.bar(
    ["Weekday", "Weekend"],
    [
        weekend_traffic.get(False, 0),
        weekend_traffic.get(True, 0)
    ]
)

# Display values above bars
ax.bar_label(
    bars,
    fmt="%.0f",
    padding=5,
    fontsize=11
)

ax.set_title("Average Traffic: Weekday vs Weekend")
ax.set_xlabel("Day Type")
ax.set_ylabel("Average Traffic Volume")
ax.set_ylim(0, weekend_traffic.max() * 1.15)

save_figure("weekday_vs_weekend.png")



# Chart 3: Traffic Volume by Weather Condition
weather_traffic = (
    df.groupby("weather_main")["traffic_volume"]
    .mean()
    .sort_values(ascending=False)
)

fig, ax = plt.subplots(figsize=(11, 7))

bars = ax.barh(
    weather_traffic.index,
    weather_traffic.values
)

# Display traffic volume at the end of each bar
ax.bar_label(
    bars,
    fmt="%.0f",
    padding=5,
    fontsize=9
)

ax.set_title("Average Traffic Volume by Weather Condition")
ax.set_xlabel("Average Traffic Volume")
ax.set_ylabel("Weather Condition")
ax.set_xlim(0, weather_traffic.max() * 1.15)

save_figure("traffic_by_weather.png")

logger.info("All traffic visualisations completed")