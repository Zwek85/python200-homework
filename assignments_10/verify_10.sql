-- Query 1: Dates in weather_raw with no matching row in weather_enriched
SELECT r.date
FROM weather_raw r
LEFT JOIN weather_enriched e ON r.date = e.date
WHERE e.date IS NULL
ORDER BY r.date;

-- Result BEFORE running transform_10.py:
-- rows returned: 366
-- first date: 2023-01-01
-- last date: 2026-12-01
-- (The last date is the test row I inserted in the Week 9 warmup. The
-- SQL Editor only displays the first 100 rows, so I confirmed the last
-- date with MAX(date) on weather_raw.)

-- Result AFTER running transform_10.py:
-- rows returned: 0


-- Query 2: Good vs. not good days
SELECT good_for_running, COUNT(*) AS day_count
FROM weather_enriched
GROUP BY good_for_running;

-- Result (after running transform_10.py):
-- good_for_running | day_count
-- true             | 157
-- false            | 209


-- Question 1: How did the result of Query 1 change between the two runs?
-- Before the transform, weather_enriched was empty, so every row in
-- weather_raw was missing from it and the query returned all of them.
-- After the transform, it returned 0 rows because every date had been
-- enriched. This shows the incremental step works: it finds only the
-- dates that still need processing, and once they are processed they no
-- longer show up, so re-running does no repeat work.

-- Question 2: Does the result of Query 2 match the good-day count my
-- Python code printed in Step 5?
-- Yes, both numbers are 157.