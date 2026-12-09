# --- ML vs. LLM in Pipelines ---

# Q1
# The ML classifier outputs a label (good or skip) for each day. It learned
# from labeled weather data, so it is fast and gives the same answer every
# time for the same input.
#
# The LLM outputs a written recommendation. It is good at language, but it
# was not trained on my weather labels.
#
# If I swapped them, the LLM's good/skip answers would be less reliable and
# could change from run to run, and the ML model could not write a
# recommendation because it only outputs a label, not text.


# Q2
# Date string to day-of-week: deterministic code, because it is a fixed
# rule with one correct answer.
#
# Classifying a job posting as entry, mid, or senior: an LLM, because it
# has to understand freeform text.
#
# Predicting churn from 15 numeric features with labeled data: a trained
# ML model, because this is structured data with known outcomes.
#
# Normalizing city names: an LLM, because it can tell that different
# spellings mean the same place.
#
# Summing a column of revenue: deterministic code, because it is simple
# math that must be exactly right.

# Q3
# Incremental processing means the pipeline only processes new records
# that have not been processed yet, instead of starting over with all of
# the data on every run.
#
# It matters for this pipeline because the LLM step costs money and time
# for every record. Processing only the new rows keeps each run fast and
# cheap.
#
# If the script re-processed all 365 records every time, I would pay for
# 365 LLM calls on every run even when nothing changed. It could also hurt
# correctness: the LLM may write a different recommendation each time, so
# rows I already processed could be overwritten with different results, or
# duplicated if the load step does not use upsert.

# --- Prompt Design ---

# Q1
SYSTEM_PROMPT_TWO_SENTENCES = (
    "You are writing a two-sentence running recommendation for a daily weather summary app. "
    "You will receive weather conditions for a single day and a machine learning prediction "
    "about whether the day is good for running. "
    "Write exactly two sentences. The first sentence must state the prediction "
    "(whether the day is good for running or not). The second sentence must explain "
    "the reasoning using the specific weather conditions. "
    "Do not use bullet points, headers, or phrases like 'Based on the data'."
)

# To accept two sentences instead of one, I would change the validation
# logic in these ways:
#   - Change the sentence-count check from exactly 1 sentence to exactly 2.
#   - Raise the maximum length limit, since two sentences are longer.
#   - Optionally check that the first sentence matches the ML prediction
#     (for example, it mentions "good" or "not ideal").

# Q2
import time


def call_with_retry(client, messages, max_retries=3):
    """Call the chat completions API, retrying on any exception."""
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Attempt {attempt} of {max_retries} failed: {e}")
            if attempt < max_retries:
                time.sleep(2)
    return None

# In a production pipeline I would use this whenever calling an outside
# service like an LLM API, because calls can fail for temporary reasons
# such as network problems, rate limits, or server errors. Retrying lets
# the pipeline recover without crashing. Returning None after the final
# failure lets the pipeline skip that record and keep going, and the
# record can be retried on the next run.