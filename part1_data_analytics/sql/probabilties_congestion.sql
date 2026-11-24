--Task 3: Probability and Congestion Analysis 

--Basic probability

WITH HourlyData_basic AS (
    SELECT
        date_time,
        AVG(traffic_volume) AS traffic_volume,
        AVG(temp) AS temp,
        weather_main,
        ROW_NUMBER() OVER (
            PARTITION BY date_time
            ORDER BY COUNT(*) DESC, weather_main
        ) AS rn
    FROM traffic_data
    WHERE traffic_volume IS NOT NULL
      AND weather_main IS NOT NULL
    GROUP BY date_time, weather_main
),
TrafficEvents AS (
    SELECT
        traffic_volume,
        temp,
        weather_main,
        CASE WHEN traffic_volume > 5500 --set as per question
             THEN 1 ELSE 0 END AS congestion,
        CASE WHEN weather_main = 'Clear'
             THEN 1 ELSE 0 END AS clear_weather
    FROM HourlyData_basic
    WHERE rn = 1
)
SELECT
    COUNT(*) AS Total_Hours,

    ROUND(AVG(congestion * 1.0), 4)
        AS P_Congestion,

    ROUND(AVG(clear_weather * 1.0), 4)
        AS P_Clear_Weather,

    ROUND(AVG(
        CASE WHEN congestion = 1
              AND clear_weather = 1
             THEN 1.0 ELSE 0 END
    ), 4) AS P_Congestion_AND_Clear

FROM TrafficEvents;

---Conditional Probability


WITH HourlyData_congestion AS (
    SELECT
        date_time,
        AVG(traffic_volume) AS traffic_volume,
        AVG(temp) AS temp,
        weather_main,
        ROW_NUMBER() OVER (
            PARTITION BY date_time
            ORDER BY COUNT(*) DESC, weather_main
        ) AS rn
    FROM traffic_data
    WHERE traffic_volume IS NOT NULL
      AND weather_main IS NOT NULL
    GROUP BY date_time, weather_main
),
TrafficEvents AS (
    SELECT
        traffic_volume,
        temp,
        weather_main
    FROM HourlyData_congestion
    WHERE rn = 1
)
SELECT
    SUM(CASE WHEN traffic_volume > 5500
             THEN 1 ELSE 0 END)
        AS Congested_Hours,

    ROUND(
        1.0 * SUM(
            CASE WHEN traffic_volume > 5500
                   AND weather_main = 'Clear'
                 THEN 1 ELSE 0 END
        ) /
        NULLIF(SUM(
            CASE WHEN traffic_volume > 5500
                 THEN 1 ELSE 0 END
        ), 0),
        4
    ) AS P_Clear_Given_Congestion,

    ROUND(
        1.0 * SUM(
            CASE WHEN traffic_volume > 5500
                   AND temp > 292
                 THEN 1 ELSE 0 END
        ) /
        NULLIF(SUM(
            CASE WHEN traffic_volume > 5500
                 THEN 1 ELSE 0 END
        ), 0),
        4
    ) AS P_HighTemp_Given_Congestion

FROM TrafficEvents;

------ odds clear vs cloudy weather 

WITH HourlyData AS (
    SELECT
        date_time,
        AVG(traffic_volume) AS traffic_volume,
        weather_main,
        ROW_NUMBER() OVER (
            PARTITION BY date_time
            ORDER BY COUNT(*) DESC, weather_main
        ) AS rn
    FROM traffic_data
    WHERE traffic_volume IS NOT NULL
      AND weather_main IS NOT NULL
    GROUP BY date_time, weather_main
),
Counts AS (
    SELECT
        SUM(CASE WHEN weather_main = 'Clear'
                  AND traffic_volume > 5500
                 THEN 1 ELSE 0 END) AS A,

        SUM(CASE WHEN weather_main = 'Clear'
                  AND traffic_volume <= 5500
                 THEN 1 ELSE 0 END) AS B,

        SUM(CASE WHEN weather_main = 'Clouds'
                  AND traffic_volume > 5500
                 THEN 1 ELSE 0 END) AS C,

        SUM(CASE WHEN weather_main = 'Clouds'
                  AND traffic_volume <= 5500
                 THEN 1 ELSE 0 END) AS D
    FROM HourlyData
    WHERE rn = 1
)
SELECT
    A AS Clear_Congested,
    B AS Clear_Not_Congested,
    C AS Cloudy_Congested,
    D AS Cloudy_Not_Congested,
    ROUND(
        (1.0 * A * D) / NULLIF(B * C, 0),
        4
    ) AS Odds_Ratio
FROM Counts;


-- Independence of Congestion and Clear Weather

WITH HourlyData AS (
    SELECT
        date_time,
        AVG(traffic_volume) AS traffic_volume,
        weather_main,
        ROW_NUMBER() OVER (
            PARTITION BY date_time
            ORDER BY COUNT(*) DESC, weather_main
        ) AS rn
    FROM traffic_data
    WHERE traffic_volume IS NOT NULL
      AND weather_main IS NOT NULL
    GROUP BY date_time, weather_main
),
Probabilities AS (
    SELECT
        AVG(
            CASE WHEN traffic_volume > 5500
                 THEN 1.0 ELSE 0 END
        ) AS P_A,

        AVG(
            CASE WHEN weather_main = 'Clear'
                 THEN 1.0 ELSE 0 END
        ) AS P_B,

        AVG(
            CASE WHEN traffic_volume > 5500
                  AND weather_main = 'Clear'
                 THEN 1.0 ELSE 0 END
        ) AS P_A_AND_B

    FROM HourlyData
    WHERE rn = 1
)
SELECT
    ROUND(P_A, 6) AS P_Congestion,
    ROUND(P_B, 6) AS P_Clear,
    ROUND(P_A_AND_B, 6) AS Observed_Joint_Probability,
    ROUND(P_A * P_B, 6) AS Expected_If_Independent,
    ROUND(ABS(P_A_AND_B - P_A * P_B), 6)
        AS Probability_Difference
FROM Probabilities;


