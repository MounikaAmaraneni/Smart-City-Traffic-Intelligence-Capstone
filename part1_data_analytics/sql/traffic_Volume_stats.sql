--2.1 Traffic volume statistics
WITH HourlyTraffic AS (
    -- One traffic volume per timestamp
    SELECT
        date_time,
        AVG(traffic_volume) AS traffic_volume
    FROM traffic_data
    WHERE traffic_volume IS NOT NULL
    GROUP BY date_time
),
OrderedTraffic AS (
    SELECT
        traffic_volume,
        ROW_NUMBER() OVER (
            ORDER BY traffic_volume
        ) AS rn,
        COUNT(*) OVER () AS total_count
    FROM HourlyTraffic
),
MedianTraffic AS (
    SELECT
        AVG(traffic_volume) AS median_volume
    FROM OrderedTraffic
    WHERE rn IN (
        (total_count + 1) / 2,
        (total_count + 2) / 2
    )
),
MeanTraffic AS (
    SELECT
        AVG(traffic_volume) AS mean_volume
    FROM HourlyTraffic
),
Statistics AS (
    SELECT
        COUNT(*) AS total_observations,
        AVG(traffic_volume) AS mean_volume,
        MIN(traffic_volume) AS min_volume,
        MAX(traffic_volume) AS max_volume,
        AVG(traffic_volume * traffic_volume)
            - AVG(traffic_volume) * AVG(traffic_volume)
            AS variance
    FROM HourlyTraffic
)
SELECT
    total_observations,
    ROUND(mean_volume, 2) AS Mean,
    ROUND(
        (SELECT median_volume FROM MedianTraffic), 2
    ) AS Median,
    ROUND(SQRT(MAX(variance, 0)), 2)
        AS Standard_Deviation,
    ROUND(variance, 2) AS Variance,
    ROUND(max_volume - min_volume, 2) AS Range,
    ROUND(min_volume, 2) AS Minimum,
    ROUND(max_volume, 2) AS Maximum
FROM Statistics;
