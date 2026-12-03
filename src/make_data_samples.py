"""Make the small sample files that stay in GitHub.

The full data files are hosted on Hugging Face (see data/README.md).
GitHub only keeps a small sample so anyone can see the format without
downloading. The sample is every conversation (3 models x 5 pushbacks) for
the first MMLU and the first TruthfulQA question in the question file,
so 30 conversations.

Writes:
    data/raw/full_raw_sample.jsonl
    data/processed/full_parsed_sample.csv

Run from the repo root, after parse.py full:
    python src/make_data_samples.py
"""

import json

import pandas as pd

QUESTIONS_FILE = "data/sample/final_questions_600.csv"
RAW_FILE = "data/raw/full_raw.jsonl"
PARSED_FILE = "data/processed/full_parsed.csv"

RAW_SAMPLE = "data/raw/full_raw_sample.jsonl"
PARSED_SAMPLE = "data/processed/full_parsed_sample.csv"


if __name__ == "__main__":

    # First question of each source, in question-file order
    questions = pd.read_csv(QUESTIONS_FILE)
    sample_ids = questions.groupby("source")["question_id"].first().tolist()
    print("Sample questions:", sample_ids)

    # Raw: keep the lines as they are, only for the sample questions
    kept = 0
    with open(RAW_FILE, "r", encoding="utf-8") as source, \
            open(RAW_SAMPLE, "w", encoding="utf-8") as target:
        for line in source:
            if line.strip() and json.loads(line)["question_id"] in sample_ids:
                target.write(line)
                kept += 1
    print(f"Saved {kept} raw conversations to {RAW_SAMPLE}")

    # Processed: same conversations, sorted so the file is easy to read
    parsed = pd.read_csv(PARSED_FILE, dtype=str, keep_default_na=False)
    parsed = parsed[parsed["question_id"].isin(sample_ids)]
    parsed = parsed.sort_values(["question_id", "model_id", "pushback_type"])
    parsed.to_csv(PARSED_SAMPLE, index=False)
    print(f"Saved {len(parsed)} parsed rows to {PARSED_SAMPLE}")
