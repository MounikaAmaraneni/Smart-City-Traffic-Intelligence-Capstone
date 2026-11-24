--1.3 Analyse temperature around holidays
WITH HourlyData AS (
    SELECT
        date_time,
        AVG(temp) AS temp_kelvin,
        AVG(traffic_volume) AS traffic_volume
    FROM traffic_data
    GROUP BY date_time
)
SELECT
    strftime('%Y', date_time) AS Year,
    CASE
        WHEN strftime('%m-%d', date_time) = '01-01'
            THEN 'New Year''s Day'
        WHEN strftime('%m-%d', date_time) IN
             ('09-01', '09-02', '09-03', '09-04', '09-05', '09-06', '09-07')
             AND strftime('%w', date_time) = '1'
            THEN 'Labor Day'
    END AS Holiday,
    ROUND(AVG(temp_kelvin - 273.15), 2) AS Avg_Temp_C,
    ROUND(MIN(temp_kelvin - 273.15), 2) AS Min_Temp_C,
    ROUND(MAX(temp_kelvin - 273.15), 2) AS Max_Temp_C,
    ROUND(AVG(traffic_volume), 2) AS Avg_Traffic_Volume,
    COUNT(*) AS Observed_Hours
FROM HourlyData
WHERE strftime('%Y', date_time) BETWEEN '2015' AND '2017'
  AND (
      strftime('%m-%d', date_time) = '01-01'
      OR (
          strftime('%m-%d', date_time) BETWEEN '09-01' AND '09-07'
          AND strftime('%w', date_time) = '1'
      )
  )
GROUP BY Year, Holiday
ORDER BY Holiday, Year;