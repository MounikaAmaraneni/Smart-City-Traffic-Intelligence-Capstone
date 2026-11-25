import pandas as pd
import logging
from pathlib import Path 

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__) 

#load the previous cleaned data set saved from feature engineering .py
BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
DATA_PATH = ROOT_DIR / "data" / "traffic_features.csv"

try:
    df = pd.read_csv(DATA_PATH,parse_dates=['date_time'])
    logger.info("Cleaned dataset loaded : %d rows , %d columns", df.shape[0] , df.shape[1])

except (OSError,ValueError,pd.errors.ParserError):
    logger.exception("Failed to load traffic data", exc_info= True)
                
    raise SystemExit(1)

#command 1 - Query traffic for a specific date/time. 

def search_traffic():

    input_date = input("Enter date and time (YYYY-MM-DD HH:MM)").strip()
    logger.info("Command : search_traffic , date=%s" , input_date)

    try :
        date = pd.to_datetime(input_date , format= "%Y-%m-%d %H:%M" , errors="raise")

    except (ValueError, TypeError):
        logger.error(
            "Invalid date format: %s. Expected YYYY-MM-DD HH:MM",
            input_date
        )
        return 
    
    result = df[df["date_time"] == date] 

    if result.empty:
        print("No traffic data available for this date/time.")
        return
    
    columns = [
            "date_time",
            "traffic_volume",
            "congestion_category",
            "temp",
            "rain_1h",
            "weather_Clear"
        ]
      # Show only available columns
    columns = [col for col in columns if col in result.columns]

    print(result[columns].to_string(index=False))

#command 2 : Identify high-traffic periods.

def high_traffic_hours():
    logger.info("Command: high_traffic_hours")
    hourly = (
        df.groupby("hour")["traffic_volume"].mean().sort_values(ascending= False)
    )
    print("\nTop 5 High-Traffic Hours:")
    print(hourly.head(5).round(0).to_string())

# Command 3: Compare weekday and weekend
def compare_weekdays():
    logger.info("Command: compare_weekdays")

    comparison = (
        df.groupby("is_weekend")["traffic_volume"]
        .mean()
    )

    print("\nAverage Traffic Volume:")
    print(f"Weekday: {comparison.get(0, 0):,.0f}")
    print(f"Weekend: {comparison.get(1, 0):,.0f}")


#main()    
def main():

    while True:
        print("\n===== SMART CITY TRAFFIC ANALYTICS =====")
        print("1. Search traffic by date/time")
        print("2. Identify high-traffic hours")
        print("3. Compare weekday and weekend traffic")
        print("4. Exit")

        choice = input("Enter your choice (1-4): ").strip()

        if choice == "1":
            search_traffic()

        elif choice == "2":
            high_traffic_hours()

        elif choice == "3":
            compare_weekdays()

        elif choice == "4":
            logger.info("Command: exit")
            print("Exiting application.")
            break

        else:
            logger.error("Invalid menu command: %s", choice)
            print("Invalid choice. Please enter a number from 1 to 4.")


if __name__ == "__main__":
    main()
