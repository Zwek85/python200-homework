import os
import requests
from dotenv import load_dotenv
from openai import OpenAI
from prefect import flow, task
from supabase import create_client

from weather_model.classifier import WeatherClassifier, FEATURES

load_dotenv()

CITY_LAT, CITY_LON = 33.749, -84.388  # Atlanta
MODEL_PATH = "models/weather_classifier.pkl"


def get_supabase():
    return create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])


@task(retries=2, retry_delay_seconds=10)
def extract():
    resp = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": CITY_LAT,
            "longitude": CITY_LON,
            "start_date": "2023-01-01",
            "end_date": "2023-12-31",
            "daily": ",".join(FEATURES),
            "timezone": "auto",
        },
        timeout=30,
    )
    resp.raise_for_status()
    daily = resp.json()["daily"]
    rows = [dict(zip(daily.keys(), vals)) for vals in zip(*daily.values())]
    for r in rows:
        r["date"] = r.pop("time")   # match your weather_raw column name
    print(f"Extracted {len(rows)} records")
    return rows


@task(retries=2, retry_delay_seconds=5)
def load_raw(rows):
    result = get_supabase().table("weather_raw").upsert(rows, on_conflict="date").execute()
    print(f"Upserted {len(result.data)} rows into weather_raw")


@task
def transform(rows):
    sb = get_supabase()
    existing = sb.table("weather_enriched").select("date").execute().data
    done = {r["date"] for r in existing}
    todo = [r for r in rows if r["date"] not in done]
    print(f"{len(done)} already enriched, {len(todo)} to process")

    if not todo:
        return []

    classifier = WeatherClassifier(MODEL_PATH)
    predictions = classifier.predict(todo)   # one batch call, same order as todo

    llm = OpenAI(
        api_key=os.environ["GROQ_API_KEY"],
        base_url="https://api.groq.com/openai/v1",
    )

    enriched = []
    for i, (row, pred) in enumerate(zip(todo, predictions), 1):
        prompt = (
            f"Weather on {row['date']}: high {row['temperature_2m_max']}°C, "
            f"low {row['temperature_2m_min']}°C, precipitation "
            f"{row['precipitation_sum']} mm, wind {row['wind_speed_10m_max']} km/h. "
            f"A model rated it '{pred.label}' for running. "
            "Write one sentence recommending what a runner should do."
        )
        try:
            resp = llm.chat.completions.create(
                model="llama-3.3-70b-versatile",   # use whatever you used in Week 10
                messages=[{"role": "user", "content": prompt}],
                max_tokens=60,
            )
            recommendation = resp.choices[0].message.content.strip()
        except Exception as e:
            print(f"LLM error on {row['date']}: {e}")
            recommendation = "Recommendation unavailable."

        enriched.append({
            "date": row["date"],
            "label": pred.label,                      # match your weather_enriched columns
            "probability": pred.probability,
            "good_for_running": pred.label == "good",
            "recommendation": recommendation,
        })
        if i % 50 == 0:
            print(f"Processed {i}/{len(todo)} records")
    return enriched


@task(retries=2, retry_delay_seconds=5)
def load_enriched(records):
    if not records:
        print("No new records to load.")
        return
    result = get_supabase().table("weather_enriched").upsert(records, on_conflict="date").execute()
    print(f"Upserted {len(result.data)} rows into weather_enriched")


@flow(log_prints=True)
def etl_pipeline():
    rows = extract()
    load_raw(rows)
    enriched = transform(rows)
    load_enriched(enriched)
    print("ETL pipeline complete.")


if __name__ == "__main__":
    etl_pipeline()