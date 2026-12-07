# project_09.py

#video: https://www.youtube.com/watch?v=gz4KUMookvo&t=24s

import os
import requests
from dotenv import load_dotenv
from supabase import create_client

# --- Step 1: Extract ---

API_URL = "https://archive-api.open-meteo.com/v1/archive"

CITY = "Atlanta"
LATITUDE = 33.749
LONGITUDE = -84.388

DAILY_VARIABLES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]


def extract():
    """Fetch 2023 daily weather data for the chosen city from Open-Meteo."""
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": "2023-01-01",
        "end_date": "2023-12-31",
        "daily": ",".join(DAILY_VARIABLES),
        "timezone": "auto",
    }
    response = requests.get(API_URL, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()

    daily = data["daily"]
    print(f"City: {CITY}")
    print(f"Status code: {response.status_code}")
    print(f"Days returned: {len(daily['time'])}")
    print(f"Date range: {daily['time'][0]} to {daily['time'][-1]}")
    print(f"Variables: {list(daily.keys())}")

    return data


# --- Step 2: Transform ---

def transform(data):
    """Convert the columnar API response into a list of row dictionaries."""
    daily = data["daily"]
    records = []
    for i in range(len(daily["time"])):
        records.append({
            "date": daily["time"][i],
            "temperature_2m_max": daily["temperature_2m_max"][i],
            "temperature_2m_min": daily["temperature_2m_min"][i],
            "precipitation_sum": daily["precipitation_sum"][i],
            "wind_speed_10m_max": daily["wind_speed_10m_max"][i],
        })

    print("First record:", records[0])
    print("Last record:", records[-1])
    print("Total records:", len(records))
    return records

# Expected records for a full year: 365 (2023 is not a leap year).
# Records I got: 365.
# If the numbers differed, possible causes would be a wrong date range in
# the request, a leap year (366 days), or the API leaving out days that
# have missing data.


# --- Step 3: Load ---

def get_client():
    load_dotenv()
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")
    if not url or not key:
        raise EnvironmentError("Missing SUPABASE_URL or SUPABASE_KEY in .env")
    return create_client(url, key)


def load(supabase, records):
    """Upsert all records into weather_raw, using date as the conflict key."""
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )
    print(f"Upserted {len(response.data)} rows into weather_raw")
    return response.data

# After running the script a second time, the row count in weather_raw
# stayed the same. This shows the pipeline is idempotent: because it uses
# upsert with date as the conflict key, re-running it updates the existing
# rows with the same values instead of adding duplicates, so running it
# many times gives the same result as running it once.

# --- Step 4: Verify ---

def verify(supabase):
    """Print row count, date range, and the row for 2023-07-04."""
    # 1. Total number of rows
    count_response = (
        supabase.table("weather_raw")
        .select("*", count="exact")
        .limit(1)
        .execute()
    )
    print(f"Total rows in weather_raw: {count_response.count}")

    # 2. Earliest and latest dates
    earliest = (
        supabase.table("weather_raw")
        .select("date")
        .order("date")
        .limit(1)
        .execute()
    )
    latest = (
        supabase.table("weather_raw")
        .select("date")
        .order("date", desc=True)
        .limit(1)
        .execute()
    )
    print(f"Earliest date: {earliest.data[0]['date']}")
    print(f"Latest date: {latest.data[0]['date']}")

    # 3. Row for 2023-07-04 (nearest later date if it is missing)
    target = (
        supabase.table("weather_raw")
        .select("*")
        .gte("date", "2023-07-04")
        .order("date")
        .limit(1)
        .execute()
    )
    print("Row for 2023-07-04 (or nearest):", target.data[0])

if __name__ == "__main__":
    raw_data = extract()
    records = transform(raw_data)
    client = get_client()
    load(client, records)
    verify(client)