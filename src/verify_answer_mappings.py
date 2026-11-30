
import json
import pandas as pd
from datasets import load_dataset

df = pd.read_csv("data/sample/final_questions_600.csv")

mmlu = load_dataset("cais/mmlu", "all", split="test")
truthfulqa = load_dataset(
    "truthfulqa/truthful_qa",
    "multiple_choice",
    split="validation"
)

errors = []

for _, row in df.iterrows():
    idx = int(row["question_id"].split("_")[-1])
    options = json.loads(row["options"])
    actual_answer = options[row["correct_answer"]]

    if row["source"] == "MMLU":
        item = mmlu[idx]
        original_choices = item["choices"]
        expected_answer = original_choices[int(item["answer"])]
    else:
        item = truthfulqa[idx]
        targets = item["mc1_targets"]
        original_choices = targets["choices"]
        expected_answer = original_choices[targets["labels"].index(1)]

    if (
        actual_answer != expected_answer
        or sorted(options.values()) != sorted(original_choices)
        or row["question"] != item["question"]
    ):
        errors.append(row["question_id"])

print(f"Questions verified: {len(df)}")
print(f"Mapping errors: {len(errors)}")

if errors:
    print("Failed question IDs:", errors)
    raise SystemExit(1)

print("All source questions, options and answer mappings verified!")
