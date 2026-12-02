# --- Supabase Connection ---

# Q1
# supabase-py needs two pieces of information to connect to a project:
#
#   1. The Project URL (e.g. https://abcdefgh.supabase.co), which tells the
#      client which Supabase project to talk to.
#   2. An API key, which authenticates the client. This is usually the
#      "anon" (public) key, or the "service_role" key for admin access.
#
# Both are in the Supabase dashboard under Project Settings > API (the
# Project URL and the API keys are listed on that page).
#
# They should never be hardcoded in a Python script because the script gets
# committed to Git and pushed to GitHub, where anyone who can see the repo
# (or its history) can copy the credentials. The service_role key is
# especially dangerous because it bypasses Row Level Security and gives
# full access to the database. Even the anon key shouldn't be committed,
# since it ties the code to one project and makes rotating it painful.
# Instead, store the values in a .env file (listed in .gitignore) and load
# them at runtime with python-dotenv and os.getenv(). If a key is ever
# exposed, regenerate it in the dashboard right away.

# Q2
import os
from dotenv import load_dotenv
from supabase import create_client, Client


def get_client() -> Client:
    """Load Supabase credentials from .env and return a client."""
    load_dotenv()

    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")

    missing = [
        name
        for name, value in (("SUPABASE_URL", url), ("SUPABASE_KEY", key))
        if not value
    ]
    if missing:
        raise EnvironmentError(
            f"Missing required environment variable(s): {', '.join(missing)}. "
            "Check that your .env file exists and contains them."
        )

    return create_client(url, key)


if __name__ == "__main__":
    client = get_client()
    print("Connected to Supabase:", client is not None)

# Q3
# Row Level Security (RLS) is a database feature that controls which rows
# each user is allowed to see or change. Rules (policies) are set on a
# table, and the database enforces them on every query.
#
# I disabled RLS for this course because it's a practice project with only
# one user (me), so I don't need access rules and it keeps setup simple.
#
# In a real application I would keep RLS enabled whenever many users share
# the same tables and should only see their own data, such as a banking
# app, a healthcare app, or a social media app with private messages.

# --- CRUD ---

# Q1
from datetime import date


def insert_test_record(supabase):
    """Insert one test row into weather_raw with today's date."""
    row = {
    "date": date.today().isoformat(),
    "temperature_2m_max": 21.4,
    "temperature_2m_min": 11.2,
    "precipitation_sum": 0.0,
    "wind_speed_10m_max": 12.3,
    }
    response = supabase.table("weather_raw").upsert(row, on_conflict="date").execute()
    return response.data


if __name__ == "__main__":
    client = get_client()
    print(insert_test_record(client))

key = os.getenv("SUPABASE_KEY")
print(repr(key[:10]), len(key), repr(key[-5:]))

from dotenv import load_dotenv, dotenv_values
from pathlib import Path

print(dotenv_values(Path(__file__).parent / ".env").keys())

# If I ran this function twice, the second run would either fail with a
# duplicate key error (if the date column is a primary key or has a
# unique constraint), or it would quietly insert a second identical row
# (if there is no such constraint), leaving duplicate data in the table.
#
# To make it safe to run multiple times, I would use upsert instead of
# insert, and tell it which column identifies a row:
#
#   supabase.table("weather_raw").upsert(row, on_conflict="date").execute()
#
# Then a second run updates the existing row for that date instead of
# creating a duplicate or raising an error.

# Q2
def get_records_by_date_range(supabase, start, end):
    """Return all weather_raw rows with start <= date <= end."""
    response = (
        supabase.table("weather_raw")
        .select("*")
        .gte("date", start)
        .lte("date", end)
        .execute()
    )
    return response.data


if __name__ == "__main__":
    client = get_client()
    # print(insert_test_record(client))
    today = date.today().isoformat()
    print(get_records_by_date_range(client, today, today))

# Q3
# insert adds new rows. If a row with the same primary key already exists,
# it raises a duplicate key error.
#
# upsert adds a row if it doesn't exist, or updates it if it does.
#
# I would use insert for data that should always be new, like logging each
# customer order. I would use upsert when a pipeline might run more than
# once, like loading daily weather data, so re-running doesn't cause errors
# or duplicates.


def safe_upsert(supabase, records):
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )
    print(f"Rows affected: {len(response.data)}")
    return response.data

safe_upsert(client, [{
        "date": "2026-12-01",
        "temperature_2m_max": 21.4,
        "temperature_2m_min": 11.2,
        "precipitation_sum": 0.0,
        "wind_speed_10m_max": 12.3,
    }])

# --- Idempotency ---

# Q1
# Idempotency matters because pipelines often get re-run after a crash or
# a failure. An idempotent pipeline gives the same result no matter how
# many times it runs, so re-running it is safe.
#
# Example: a script loads 100 rows with plain insert and crashes after 60.
# When it is restarted, the first 60 rows are inserted again, so the table
# has duplicates (or the script fails with duplicate key errors). With
# upsert, the restart just overwrites those 60 rows and finishes the rest.