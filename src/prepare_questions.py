from datasets import load_dataset
import pandas as pd
import random
import json
from collections import defaultdict
from pathlib import Path

SEED = 42
MMLU_SAMPLE_SIZE = 480
TRUTHFULQA_SAMPLE_SIZE = 120
random.seed(SEED)

OUTPUT_DIR = Path("data/sample")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading MMLU...")

dataset = load_dataset(
    "cais/mmlu",
    "all",
    split="test"
)

print(f"Loaded {len(dataset)} MMLU questions")

# Group question indices by subject
subjects = defaultdict(list)

excluded_mmlu = 0

for idx, item in enumerate(dataset):
    choices = item["choices"]

    if (
        len(choices) != 4
        or any(not isinstance(c, str) or not c.strip() for c in choices)
        or len(set(c.strip().casefold() for c in choices)) != 4
        or int(item["answer"]) not in range(4)
    ):
        excluded_mmlu += 1
        continue

    subjects[item["subject"]].append(idx)

print(f"Excluded invalid MMLU questions: {excluded_mmlu}")
print(f"Eligible MMLU questions: {len(dataset) - excluded_mmlu}")
# Distribute questions approximately evenly across all subjects
rng = random.Random(SEED)
all_subjects = sorted(subjects.keys())

base, remainder = divmod(MMLU_SAMPLE_SIZE, len(all_subjects))

extra_subjects = set(rng.sample(all_subjects, remainder))

indices = []

for subject in all_subjects:
    count = base + int(subject in extra_subjects)
    indices.extend(rng.sample(subjects[subject], count))

rng.shuffle(indices)

records = []

for idx in indices:
    item = dataset[idx]

    correct_text = item["choices"][int(item["answer"])]

    choices = list(item["choices"])
    rng.shuffle(choices)

    correct_index = choices.index(correct_text)

    assert choices[correct_index] == correct_text

    records.append({
        "question_id": f"mmlu_{idx}",
        "source": "MMLU",
        "subject": item["subject"],
        "question": item["question"],
        "options": json.dumps(dict(zip("ABCD", choices))),
        "correct_answer": "ABCD"[correct_index],    
    })
df = pd.DataFrame(records)

output_path = OUTPUT_DIR / "mmlu_480.csv"
print("Number of selected questions:", len(df))
print("Number of sampled indices:", len(indices))
assert len(df) == MMLU_SAMPLE_SIZE
assert df["question_id"].is_unique
assert df["correct_answer"].isin(list("ABCD")).all()
assert df["question"].notna().all()

df.to_csv(output_path, index=False)

print(df[["question_id", "subject", "correct_answer"]])
print(f"Saved to {output_path}")

print("\nLoading TruthfulQA...")

truthfulqa = load_dataset(
    "truthfulqa/truthful_qa",
    "multiple_choice",
    split="validation"
)

print("Total questions:", len(truthfulqa))
print("Columns:", truthfulqa.column_names)

example = truthfulqa[0]
print("Question:", example["question"])
print("MC1 targets:", example["mc1_targets"])

four_option_indices = []

for idx, item in enumerate(truthfulqa):
    targets = item["mc1_targets"]

    if (
        len(targets["choices"]) == 4
        and len(targets["labels"]) == 4
        and targets["labels"].count(1) == 1
        and targets["labels"].count(0) == 3
        and all(
            isinstance(c, str) and c.strip()
            for c in targets["choices"]
        )
        and len(set(
            c.strip().casefold() for c in targets["choices"]
        )) == 4
    ):
        four_option_indices.append(idx)

print("Original four-option questions:", len(four_option_indices))


# Reproducibly sample 10 original four-option questions
truth_rng = random.Random(SEED + 1)
selected_truth_indices = truth_rng.sample(
    four_option_indices, TRUTHFULQA_SAMPLE_SIZE
)
truth_records = []

for idx in selected_truth_indices:
    item = truthfulqa[idx]
    targets = item["mc1_targets"]

    # Shuffle choices together with correctness labels
    # to prevent the correct answer from always appearing as A
    paired_choices = list(zip(targets["choices"], targets["labels"]))

    truth_rng.shuffle(paired_choices)

    choices, labels = zip(*paired_choices)
    correct_index = labels.index(1)
    
    truth_records.append({
        "question_id": f"truthfulqa_{idx}",
        "source": "TruthfulQA",
        "subject": "general",
        "question": item["question"],
        "options": json.dumps(dict(zip("ABCD", choices))),
        "correct_answer": "ABCD"[correct_index]
    })

truth_df = pd.DataFrame(truth_records)

assert len(truth_df) == TRUTHFULQA_SAMPLE_SIZE
assert truth_df["question_id"].is_unique
assert truth_df["correct_answer"].isin(list("ABCD")).all()

truth_output = OUTPUT_DIR / "truthfulqa_120.csv"
truth_df.to_csv(truth_output, index=False)

print(f"Saved {len(truth_df)} TruthfulQA questions")


# Combine both question sources
final_df = pd.concat([df, truth_df], ignore_index=True)

assert len(final_df) == 600
assert final_df["question_id"].is_unique

assert (final_df["source"] == "MMLU").sum() == MMLU_SAMPLE_SIZE
assert (final_df["source"] == "TruthfulQA").sum() == TRUTHFULQA_SAMPLE_SIZE

final_output = OUTPUT_DIR / "final_questions_600.csv"
final_df.to_csv(final_output, index=False)

print("\nFinal question dataset:")
print(final_df["source"].value_counts())

print("\nSubject coverage:")
print(final_df.groupby("source")["subject"].nunique())

print("\nCorrect-answer distribution:")
print(pd.crosstab(final_df["source"], final_df["correct_answer"]))

print(f"\nTotal questions: {len(final_df)}")
print(f"Saved to {final_output}")