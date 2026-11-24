--2.2 Correlation analysis

WITH HourlyData AS (
    SELECT
        date_time,
        AVG(temp) AS temperature,
        AVG(traffic_volume) AS traffic_volume
    FROM traffic_data
    WHERE temp IS NOT NULL
      AND temp > 0
      AND traffic_volume IS NOT NULL
    GROUP BY date_time
),
Stats AS (
    SELECT
        COUNT(*) AS n,
        SUM(temperature) AS sum_x,
        SUM(traffic_volume) AS sum_y,
        SUM(temperature * traffic_volume) AS sum_xy,
        SUM(temperature * temperature) AS sum_x2,
        SUM(traffic_volume * traffic_volume) AS sum_y2
    FROM HourlyData
)
SELECT
    n AS Total_Observations,
    ROUND(
        (n * sum_xy - sum_x * sum_y) /
        NULLIF(
            SQRT(
                (n * sum_x2 - sum_x * sum_x) *
                (n * sum_y2 - sum_y * sum_y)
            ),
            0
        ),
        4
    ) AS Correlation_Coefficient
FROM Stats;
