-- Query 1: Row count and date range
SELECT
    COUNT(*) AS total_rows,
    MIN(date) AS earliest_date,
    MAX(date) AS latest_date
FROM weather_raw;

-- Result:
-- total_rows | earliest_date | latest_date
-- 366        | 2023-01-01    | 2026-12-01


-- Query 2: Rows with a missing value in at least one weather column
SELECT COUNT(*) AS rows_with_nulls
FROM weather_raw
WHERE temperature_2m_max IS NULL
   OR temperature_2m_min IS NULL
   OR precipitation_sum IS NULL
   OR wind_speed_10m_max IS NULL;

-- Result:
-- rows_with_nulls
-- 0


-- Do the SQL results match the Python results from Step 4?
-- Yes. The row count, earliest date, and latest date from SQL match what
-- verify() printed in Python, because both read the same weather_raw table.
--
-- Is the row count exactly what I expected for one year of daily data?
-- No. One year of daily data (2023) should be 365 rows, but the table has
-- 366. The extra row is the test record I inserted during the warmup
-- which has today's date, 2026-12-01.
-- That is also why the latest date is 2026-12-01 and not 2023-12-31.
-- The pipeline in project_09.py only wrote the 365 days of 2023, and
-- because it uses upsert on date, running it twice did not add more rows.