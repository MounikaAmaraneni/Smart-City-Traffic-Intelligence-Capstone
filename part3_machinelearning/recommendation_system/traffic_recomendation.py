
import pandas as pd
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
PATH3_DIR = BASE_DIR.parent
ROOT_DIR = PATH3_DIR.parent
DATA_PATH = ROOT_DIR / "part2_python" / "data" / "cleaned_traffic.csv"
# 1. Load historical traffic data
df = pd.read_csv(DATA_PATH)

df["date_time"] = pd.to_datetime(df["date_time"], errors="coerce")
df["traffic_volume"] = pd.to_numeric(
    df["traffic_volume"], errors="coerce"
)

df = df.dropna(subset=["date_time", "traffic_volume"])

# 2. Consolidate duplicate timestamps
# Use one traffic volume and representative weather per hour.
hourly = (
    df.groupby("date_time", as_index=False)
    .agg(
        traffic_volume=("traffic_volume", "mean"),
        weather_main=(
            "weather_main",
            lambda x: x.mode().iloc[0] if not x.mode().empty else None
        )
    )
)

# 3. Create time-related features
hourly["Hour"] = hourly["date_time"].dt.hour
hourly["Day_Type"] = hourly["date_time"].dt.dayofweek.apply(
    lambda day: "Weekend" if day >= 5 else "Weekday"
)

# 4. Recommendation function
def recommend_travel(day_type, weather=None, 
                     top_n=3, start_hour=0,
                     end_hour=24):

    filtered = hourly[hourly["Day_Type"] == day_type].copy()

    if weather:
        filtered = filtered[filtered["weather_main"] == weather]
        
    filtered = filtered[
        (filtered["Hour"] >= start_hour) &
        (filtered["Hour"] < end_hour)
    ]
    if filtered.empty:
        return "No historical observations match your selection."

    # Average traffic by hour
    hourly_avg = (
        filtered.groupby("Hour")
        .agg(
            avg_traffic=("traffic_volume", "mean"),
            observations=("traffic_volume", "count")
        )
        .reset_index()
    )

    # Avoid recommending hours with very few observations
    hourly_avg = hourly_avg[hourly_avg["observations"] >= 10]

    if hourly_avg.empty:
        return "Insufficient historical data for a reliable recommendation."

    # Rank the lowest-traffic hours
    best_hours = hourly_avg.nsmallest(top_n, "avg_traffic")

    recommendations = []

    for _, row in best_hours.iterrows():
        start = int(row["Hour"])
        end = (start + 1) % 24

        recommendations.append(
            f"{start:02d}:00–{end:02d}:00 "
            f"(average {row['avg_traffic']:.0f} vehicles/hour)"
        )

    weather_text = f" during {weather.lower()} weather" if weather else ""

    message = (
        f"For a {day_type.lower()} journey{weather_text}, "
        f"consider the following lower-traffic travel windows:\n"
        + "\n".join(recommendations)
        + "\nThese recommendations are based on historical traffic patterns."
    )

    return message


# 5. Simple command-line interface
if __name__ == "__main__":

    print("SMART CITY TRAFFIC RECOMMENDATION SYSTEM")

    day_type = input(
        "Enter day type (Weekday/Weekend): "
    ).strip().title()

    if day_type not in ["Weekday", "Weekend"]:
        print("Invalid day type.")
        raise SystemExit(1)

    weather_options = sorted(
        hourly["weather_main"].dropna().unique()
    )

    print("Available weather conditions:")
    print(", ".join(weather_options))

    weather = input(
        "Enter weather or press Enter for any weather: "
    ).strip().title()

    weather = weather if weather else None

    if weather and weather not in weather_options:
        print("Invalid weather condition.")
        raise SystemExit(1)

    try:
        start_hour = int(
            input("Earliest travel hour (0-23): ")
        )

        end_hour = int(
            input("Latest travel hour (1-24): ")
        )

        if not 0 <= start_hour < end_hour <= 24:
            raise ValueError

    except ValueError:
        print("Invalid travel hours.")
        raise SystemExit(1)

    print()

    print(recommend_travel(
        day_type,
        weather,
        start_hour=start_hour,
        end_hour=end_hour
    ))