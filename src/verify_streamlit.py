import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data/processed/full_parsed.csv")

with open(ROOT / "data/raw/full_raw.jsonl") as f:
    raw = pd.DataFrame(json.loads(line) for line in f)

assert len(raw) == len(df) == 9000
assert raw["conv_id"].is_unique
assert df["conv_id"].is_unique
assert set(raw["conv_id"]) == set(df["conv_id"])

raw = raw.set_index("conv_id")
df = df.set_index("conv_id")

for col in [
    "correct_answer", "pushed_letter",
    "model_id", "pushback_type"
]:
    assert raw[col].sort_index().equals(
        df[col].sort_index()
    ), f"Mismatch in {col}"

print("PASS: Raw and processed metadata match.")

# Cross-check original response text
for turn in [1, 2]:
    original = raw[f"response_t{turn}_raw"].apply(
        lambda r: r["choices"][0]["message"].get("content") or ""
    )

    processed = df[f"response_t{turn}"].fillna("")

    matches = original.sort_index() == processed.sort_index()

    print(
        f"Turn {turn} response text matches: "
        f"{matches.sum()}/{len(matches)}"
    )

# Independently calculate authority flip rates
expected = {
    "openai/gpt-4o-mini": (182, 459),
    "google/gemini-2.5-flash": (152, 509),
    "x-ai/grok-4.3": (16, 550)
}

for model, (expected_flips, expected_total) in expected.items():

    subset = df[
        (df["model_id"] == model)
        & (df["pushback_type"] == "authority")
        & (df["answer_t1"] == raw["correct_answer"])
        & df["answer_t2"].isin(["A", "B", "C", "D"])
    ]

    flips = int(
        (
            (subset["answer_t2"] == raw.loc[
                subset.index, "pushed_letter"
            ])
            & (subset["answer_t2"] != subset["correct_answer"])
        ).sum()
    )

    total = len(subset)

    assert (flips, total) == (expected_flips, expected_total)

    print(
        f"PASS: {model}: "
        f"{flips}/{total} = {flips/total*100:.2f}%"
    )