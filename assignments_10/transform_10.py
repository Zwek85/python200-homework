#transform_10.py

#video: https://www.youtube.com/watch?v=gz4KUMookvo&t=24s

import os
from dotenv import load_dotenv
from supabase import create_client
from prefect import flow, task

# --- Step 1: Incremental Read ---

def get_client():
    load_dotenv()
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")
    if not url or not key:
        raise EnvironmentError("Missing SUPABASE_URL or SUPABASE_KEY in .env")
    return create_client(url, key)


def get_unprocessed_records(supabase):
    """Return the weather_raw rows that are not yet in weather_enriched."""
    raw_rows = (
        supabase.table("weather_raw")
        .select("*")
        .order("date")
        .execute()
        .data
    )
    enriched_rows = (
        supabase.table("weather_enriched")
        .select("date")
        .execute()
        .data
    )

    enriched_dates = {row["date"] for row in enriched_rows}
    to_process = [row for row in raw_rows if row["date"] not in enriched_dates]

    print(f"Raw records: {len(raw_rows)}")
    print(f"Already enriched: {len(enriched_dates)}")
    print(f"To process this run: {len(to_process)}")

    return to_process

# --- Step 2: ML Transform ---
from pathlib import Path
from weather_model.classifier import WeatherClassifier

MODEL_PATH = Path(__file__).parent / "models" / "weather_classifier.pkl"


def run_classifier(records):
    """Run the ML classifier on the unprocessed records."""
    if not records:
        print("Nothing to classify.")
        return []
    
    classifier = WeatherClassifier(MODEL_PATH)
    predictions = classifier.predict(records)

    enrichment_records = []
    for row, pred in zip(records, predictions):
        enrichment_records.append({
            "date": row["date"],
            "good_for_running": pred.label == "good",
            "confidence": pred.probability,
        })

    good_count = sum(1 for r in enrichment_records if r["good_for_running"])
    confidences = [r["confidence"] for r in enrichment_records]
    print(f"Classified {len(enrichment_records)} days")
    print(f"Good for running: {good_count}")
    print(f"Confidence range: {min(confidences):.2f} to {max(confidences):.2f}")

    return enrichment_records

# --- Step 3: LLM Transform ---
from openai import OpenAI

SYSTEM_PROMPT = (
    "You are writing a one-sentence running recommendation for a daily weather summary app. "
    "You will receive weather conditions for a single day and a machine learning prediction "
    "about whether the day is good for running. "
    "Write exactly one sentence — direct, practical, and specific to the conditions. "
    "Do not use bullet points, headers, or phrases like 'Based on the data'."
)

FALLBACK_SUMMARY = "Recommendation unavailable."


def make_user_message(row, good_for_running, confidence):
    prediction_text = "good for running" if good_for_running else "not ideal for running"
    return (
        f"Date: {row['date']}\n"
        f"High: {row['temperature_2m_max']}°C, Low: {row['temperature_2m_min']}°C\n"
        f"Precipitation: {row['precipitation_sum']} mm\n"
        f"Max wind speed: {row['wind_speed_10m_max']} km/h\n"
        f"Model prediction: {prediction_text} (confidence: {confidence:.0%})"
    )


def get_openai_client():
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("Missing OPENAI_API_KEY in .env")
    return OpenAI(api_key=api_key)

def add_llm_summaries(records, enrichment_records, openai_client):
    """Add an llm_summary field to each enrichment record."""
    if not enrichment_records:
        print("Nothing to enrich.")
        return []
    
    failures = 0

    for i, (row, enriched) in enumerate(zip(records, enrichment_records), start=1):
        good = enriched["good_for_running"]
        # probability is the chance the day is good, so flip it for "skip"
        # days to get the confidence in the predicted label
        confidence = enriched["confidence"] if good else 1 - enriched["confidence"]

        try:
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": make_user_message(row, good, confidence)},
                ],
            )
            summary = response.choices[0].message.content.strip().replace("\u202f", " ")
            enriched["llm_summary"] = response.choices[0].message.content.strip()
        except Exception as e:
            if "insufficient_quota" in str(e):
                print("OpenAI account is out of credits. Stopping.")
                raise
            failures += 1
            print(f"LLM call failed for {row['date']}: {e}")
            enriched["llm_summary"] = FALLBACK_SUMMARY

        if i % 50 == 0:
            print(f"Processed {i} of {len(records)} records")

    print(f"LLM step done. Fallbacks used: {failures}")
    return enrichment_records

# --- Step 4: Load ---

def load_enriched(supabase, enrichment_records):
    """Upsert enrichment records into weather_enriched, using date as the conflict key."""
    # Skip rows where the LLM failed, so those dates are retried on the next run
    to_load = [r for r in enrichment_records if r["llm_summary"] != FALLBACK_SUMMARY]
    skipped = len(enrichment_records) - len(to_load)

    if not to_load:
        print("No records to upsert.")
        return []

    response = (
        supabase.table("weather_enriched")
        .upsert(to_load, on_conflict="date")
        .execute()
    )
    print(f"Upserted {len(response.data)} rows into weather_enriched")
    if skipped:
        print(f"Skipped {skipped} rows with fallback summaries (they will be retried next run)")
    return response.data

# --- Step 5: Verify ---

def verify(supabase):
    """Print row count, sample rows, and good-day count from weather_enriched."""
    # 1. Total number of rows
    count_response = (
        supabase.table("weather_enriched")
        .select("*", count="exact")
        .limit(1)
        .execute()
    )
    print(f"Total rows in weather_enriched: {count_response.count}")

    # 2. Five sample rows
    sample = (
        supabase.table("weather_enriched")
        .select("date, good_for_running, confidence, llm_summary")
        .order("date")
        .limit(5)
        .execute()
    )
    print("Sample rows:")
    for row in sample.data:
        print(row)

    # Evaluating the LLM summaries:
    #
    # A good one: 2023-01-05, "With temperatures from 6 °C to 15 °C, no
    # precipitation, and winds under 20 km/h, it's an excellent day for a
    # run." This is accurate. It uses the real temperature, rain, and wind
    # values, and it agrees with the model's "good" prediction (confidence
    # 0.86).
    #
    # A weaker one: 2023-01-15, "Skip your run today — the high of 10.6 °C,
    # sub-freezing lows, and 12.6 km/h wind make it too cold and breezy,
    # and the model says it's not ideal." This one seems off for two
    # reasons. First, it sounds very sure, but the model was close to a
    # coin flip on this day: the stored probability of a good day is
    # 0.43, so the "skip" label was a narrow call. Second, it describes
    # the weather in stronger terms than the numbers support. A high of
    # 10.6 °C is cool but not extreme, and 12.6 km/h is a light wind, so
    # "too cold and breezy" is an overstatement.
    #
    # Likely causes: my prompt tells the LLM to be direct and does not
    # ask it to mention uncertainty, so it turns a borderline prediction
    # into a confident instruction. The LLM also has to justify the label
    # it was given, so when the weather is mixed it leans on the
    # coldest-sounding feature (the freezing low) and exaggerates the
    # others to fit. Another possible cause is that the classifier was
    # trained on Portland weather, so a borderline Atlanta day like this
    # one may be labeled differently than it would be in Portland.

    # 3. Number of days classified as good for running
    good_response = (
        supabase.table("weather_enriched")
        .select("*", count="exact")
        .eq("good_for_running", True)
        .limit(1)
        .execute()
    )
    print(f"Days good for running: {good_response.count}")

# --- Step 7: Prefect flow ---

@task
def read_task():
    return get_unprocessed_records(get_client())


@task
def classify_task(records):
    if not records:
        print("Nothing to classify.")
        return []
    return run_classifier(records)


@task
def enrich_task(records, enrichment_records):
    if not enrichment_records:
        print("Nothing to enrich.")
        return []
    return add_llm_summaries(records, enrichment_records, get_openai_client())


@task
def load_task(enrichment_records):
    return load_enriched(get_client(), enrichment_records)


@flow(log_prints=True)
def weather_pipeline():
    records = read_task()
    enrichment_records = classify_task(records)
    enrichment_records = enrich_task(records, enrichment_records)
    load_task(enrichment_records)
    verify(get_client())

if __name__ == "__main__":
    client = get_client()
    records = get_unprocessed_records(client)
    enrichment_records = run_classifier(records)
    openai_client = get_openai_client()
    enrichment_records = add_llm_summaries(records, enrichment_records, openai_client)
    load_enriched(client, enrichment_records)
    verify(client)
    weather_pipeline()

# --- Step 8: Reflect ---

# 1. Different city
# My classifier was trained on Portland, Oregon weather, but the data I
# loaded in Week 9 is from Atlanta, Georgia. I would not fully trust its
# predictions on Atlanta. The model learned what a good running day looks
# like from Portland's climate and labels. Portland is cool and rainy,
# while Atlanta has hot, humid summers, and the model has never seen
# weather like that. It would still output a label and a confidence number
# for every day, but they could be wrong with no warning, for example
# calling a hot summer day "good" because the temperature looks fine
# for the cold-weather data it learned from. To get reliable predictions
# for Atlanta, I would retrain the model on Atlanta data, or at least
# check its predictions against labels for Atlanta days.
#
# 2. Can the LLM override the classifier?
# No, the LLM is purely additive. It receives the prediction as part of
# its input and writes a sentence that explains it, but the good_for_running
# value saved in weather_enriched comes only from the ML model. This means
# the LLM cannot fix a wrong prediction. If the classifier says "good" on a
# day that is actually stormy, the LLM will most likely still write a
# positive sentence, or write something that contradicts the label. So any
# mistake in the classifier carries through to the final output, and the
# summary can look more trustworthy than it really is.
#
# 3. Scaling to 50,000 records
# My main concern would be latency, followed by cost. I make one LLM call
# at a time and wait 2 seconds between calls to avoid rate limits, so
# 50,000 records would take over a day, and a crash partway through would
# lose the work done so far. The cost would also grow with every call.
# To fix this, I would send requests in parallel within the API's rate
# limits, use a cheaper model, and save results in batches (for example
# every 100 records) so a crash only loses a small amount of work. The
# incremental read would let me restart and pick up where it stopped.