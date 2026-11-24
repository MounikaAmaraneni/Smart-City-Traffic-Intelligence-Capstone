
-- Task 1.2 Annual Traffic Trends

WITH HourlyData AS (
    SELECT
        date_time,
        AVG(traffic_volume) AS traffic_volume
    FROM traffic_data
    WHERE traffic_volume IS NOT NULL
    GROUP BY date_time
),
YearlyTraffic AS (
    SELECT
        strftime('%Y', date_time) AS Year,
        COUNT(*) AS Observed_Hours,
        SUM(traffic_volume) AS Total_Traffic_Volume,
        ROUND(AVG(traffic_volume), 2) AS Avg_Traffic_Volume
    FROM HourlyData
    WHERE strftime('%Y', date_time)
          BETWEEN '2012' AND '2017'
    GROUP BY strftime('%Y', date_time)
)
SELECT
    Year,
    Observed_Hours,
    Total_Traffic_Volume,
    Avg_Traffic_Volume,

    Total_Traffic_Volume -
        LAG(Total_Traffic_Volume) OVER (
            ORDER BY Year
        ) AS Volume_Change,

    ROUND(
        100.0 *
        (Total_Traffic_Volume -
         LAG(Total_Traffic_Volume) OVER (
             ORDER BY Year
         ))
        / NULLIF(
            LAG(Total_Traffic_Volume) OVER (
                ORDER BY Year
            ), 0
        ), 2
    ) AS Percentage_Change

FROM YearlyTraffic
ORDER BY Year;
