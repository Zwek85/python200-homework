-- Query 1: Raw table summary
SELECT COUNT(*) AS total_rows,
       MAX(loaded_at) AS latest_loaded_at
FROM weather_raw;
-- Result:
-- total_rows | latest_loaded_at
-- 366        | 2026-12-02 03:34:43.470227+00

-- Query 2: Enriched table summary
SELECT COUNT(*) AS total_rows,
       MAX(enriched_at) AS latest_enriched_at,
       ROUND(
         100.0 * (SELECT COUNT(*) FROM weather_enriched WHERE good_for_running = true)
         / COUNT(*),
         1
       ) AS pct_good_for_running
FROM weather_enriched;
-- Result:
-- total_rows | latest_enriched_at             | pct_good_for_running
-- 366        | 2026-12-08 17:18:19.288032+00  | 42.9

-- Question 1: Are the latest loaded_at and enriched_at from the pipeline run I just finished?
-- No. The latest loaded_at (2026-12-02) and enriched_at (2026-12-08) are both from
-- earlier runs. DEFAULT now() only fires when a row is first inserted, and my
-- load_raw upsert updated existing rows without resetting loaded_at. In the
-- transform task, the incremental check found all 366 dates already in
-- weather_enriched and skipped them, so load_enriched had nothing new to write.

-- Question 2: Is the percentage of good running days what I expected for my city?
-- 42.9% is [about what / higher than / lower than] I expected for Atlanta.
-- Atlanta has mild springs and falls that are good for
-- running, but hot, humid summers and rainy days cut into the total. The model
-- was trained on Portland data, so its idea of a good day may not match Atlanta's climate.

