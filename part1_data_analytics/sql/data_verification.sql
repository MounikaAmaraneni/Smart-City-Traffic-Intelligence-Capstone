-- Verify table structure
PRAGMA table_info(traffic_data);

-- Verify loaded records
SELECT COUNT(*) AS Total_Records
FROM traffic_data;

-- Preview records
SELECT *
FROM traffic_data
LIMIT 10;

-- Verify date coverage and unique hours
SELECT
    MIN(date_time) AS Start_Date,
    MAX(date_time) AS End_Date,
    COUNT(DISTINCT date_time) AS Unique_Hours
FROM traffic_data;