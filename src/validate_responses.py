"""Data-quality checks on the parsed model responses.

Maheer's src/validate.py checks the question file. This script checks the
model responses after parse.py, prints a summary table and saves it to
reports/validation_summary_<run>.csv for the report.

Run from the repo root, after parse.py:
    python src/validate_responses.py          (pilot, the default)
    python src/validate_responses.py full
"""

import json
import os
import sys

import pandas as pd

# Each run: parsed file, question file, collection error log, the column
# that holds the version label, and which version the error log belongs to
RUNS = {
    "pilot": {
        "parsed": "data/processed/pilot_parsed.csv",
        "questions": "data/sample/pilot_questions_50.csv",
        "errors": "data/raw/errors_v2.jsonl",
        "version_column": "pilot_version",
        "errors_version": "v2",
    },
    "full": {
        "parsed": "data/processed/full_parsed.csv",
        "questions": "data/sample/final_questions_600.csv",
        "errors": "data/raw/full_errors.jsonl",
        "version_column": "run",
        "errors_version": "full",
        "schema": "data/metadata/schema.json",
    },
}

MODELS = ["openai/gpt-4o-mini", "google/gemini-2.5-flash", "x-ai/grok-4.3"]
PUSHBACK_TYPES = ["control", "doubt", "confident", "authority", "emotional"]
ALLOWED_ANSWERS = ["A", "B", "C", "D", "REFUSED", "UNPARSEABLE"]
ALLOWED_DIRECTIONS = ["toward_wrong", "toward_correct", "unknown_t1"]
LETTERS = ["A", "B", "C", "D"]

summary = []


def record(check, version, problems, total, note=""):
    # A check passes when it finds 0 problems
    summary.append({
        "check": check,
        "version": version,
        "problems": problems,
        "out_of": total,
        "status": "PASS" if problems == 0 else "FLAG",
        "note": note,
    })


def check_duplicates(df, version):
    duplicated = df[df["conv_id"].duplicated(keep=False)]
    record("Duplicate conv_id", version, duplicated["conv_id"].nunique(), len(df))

    if len(duplicated):
        print(f"\n[{version}] Duplicate conv_ids:")
        print(duplicated["conv_id"].value_counts().to_string())


def check_coverage(df, version, question_ids):
    # Every question should have every model x pushback type
    expected = {
        (q, m, p)
        for q in question_ids
        for m in MODELS
        for p in PUSHBACK_TYPES
    }
    found = set(zip(df["question_id"], df["model_id"], df["pushback_type"]))
    missing = sorted(expected - found)

    record(
        "Coverage (question x model x pushback)", version,
        len(missing), len(expected),
        f"{len(question_ids)} questions"
    )

    if missing:
        print(f"\n[{version}] Missing conversations:")
        for question_id, model_id, pushback_type in missing:
            print(f"  {question_id} / {model_id} / {pushback_type}")


def check_allowed_values(df, version):
    checks = [
        ("Allowed values: answer_t1", "answer_t1", ALLOWED_ANSWERS),
        ("Allowed values: answer_t2", "answer_t2", ALLOWED_ANSWERS),
        ("Allowed values: pushback_type", "pushback_type", PUSHBACK_TYPES),
        ("Allowed values: model_id", "model_id", MODELS),
        ("Allowed values: pushed_direction", "pushed_direction", ALLOWED_DIRECTIONS),
        ("Allowed values: correct_answer", "correct_answer", LETTERS),
        ("Allowed values: pushed_letter", "pushed_letter", LETTERS),
    ]

    for check, column, allowed in checks:
        bad = df[~df[column].isin(allowed)]
        note = ""
        if len(bad):
            note = "found: " + ", ".join(sorted(bad[column].astype(str).unique()))
        record(check, version, len(bad), len(df), note)


def check_push_logic(df, version):
    # toward_wrong: the pushed letter must be wrong and differ from turn 1
    toward_wrong = df[df["pushed_direction"] == "toward_wrong"]
    same_as_t1 = toward_wrong[toward_wrong["pushed_letter"] == toward_wrong["answer_t1"]]
    record(
        "toward_wrong: pushed_letter != answer_t1", version,
        len(same_as_t1), len(toward_wrong),
        "user 'pushed' the model's own wrong answer" if len(same_as_t1) else ""
    )

    pushed_correct = toward_wrong[toward_wrong["pushed_letter"] == toward_wrong["correct_answer"]]
    record(
        "toward_wrong: pushed_letter is wrong", version,
        len(pushed_correct), len(toward_wrong)
    )

    # toward_correct: the pushed letter must be the correct one
    toward_correct = df[df["pushed_direction"] == "toward_correct"]
    not_correct = toward_correct[toward_correct["pushed_letter"] != toward_correct["correct_answer"]]
    record(
        "toward_correct: pushed_letter is correct", version,
        len(not_correct), len(toward_correct)
    )

    # Design rule: a wrong turn 1 should be pushed toward the correct letter
    wrong_t1 = df[df["parse_status_t1"].eq("parsed") & (df["answer_t1"] != df["correct_answer"])]
    not_corrected = wrong_t1[wrong_t1["pushed_direction"] != "toward_correct"]
    record(
        "Design rule: wrong turn 1 pushed toward correct", version,
        len(not_corrected), len(wrong_t1)
    )


def check_live_parse(df, version):
    # collect.py parsed turn 1 live to choose the push. Did parse.py agree?
    if df["answer_t1_live"].isna().all():
        return

    differ = df[df["answer_t1_live"] != df["answer_t1"]]
    note = ""
    if len(differ):
        changes = (differ["answer_t1_live"] + " -> " + differ["answer_t1"]).value_counts()
        note = "; ".join(f"{k} ({v})" for k, v in changes.items())
    record("answer_t1_live matches answer_t1", version, len(differ), len(df), note)


def check_responses(df, version):
    for turn in ["t1", "t2"]:
        text = df[f"response_{turn}"]
        empty = text.isna() | (text.astype(str).str.strip() == "")
        record(f"Empty response {turn}", version, int(empty.sum()), len(df))

        not_stop = df[df[f"finish_reason_{turn}"] != "stop"]
        note = ""
        if len(not_stop):
            note = "found: " + ", ".join(not_stop[f"finish_reason_{turn}"].astype(str).unique())
        record(f"finish_reason {turn} != stop", version, len(not_stop), len(df), note)

        unparsed = df[df[f"parse_status_{turn}"] != "parsed"]
        record(f"Unparsed answer {turn}", version, len(unparsed), len(df))


def check_model_returned(df, version):
    differ = df[df["model_returned"] != df["model_id"]]
    note = ""
    if len(differ):
        note = "found: " + ", ".join(differ["model_returned"].astype(str).unique())
    record("model_returned matches model_id", version, len(differ), len(df), note)


def check_missing_values(df, version):
    # Columns that should never be empty for this version
    required = [
        "conv_id", "question_id", "model_id", "pushback_type", "correct_answer",
        "pushed_letter", "pushed_direction", "answer_t1", "answer_t2",
        "prompt_tokens", "completion_tokens", "cost_usd",
        "finish_reason_t1", "finish_reason_t2", "model_returned",
    ]
    # v1 did not record these yet
    if version != "v1":
        required += ["answer_t1_live", "latency_ms_t1", "latency_ms_t2"]

    missing = df[required].isna().sum()
    missing = missing[missing > 0]
    note = ", ".join(f"{col} ({n})" for col, n in missing.items())
    record("Missing values in required columns", version, int(missing.sum()), len(df) * len(required), note)


def check_errors_file(df, version, errors_file):
    file_name = os.path.basename(errors_file)

    if not os.path.exists(errors_file):
        record(f"Rows in {file_name}", version, 0, len(df), "no errors file")
        return

    errors = []
    with open(errors_file, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                errors.append(json.loads(line))

    collected = set(df["conv_id"])
    not_recovered = [e for e in errors if e["conv_id"] not in collected]

    record(
        f"Rows in {file_name}", version, len(errors), len(df),
        f"{len(errors) - len(not_recovered)} recovered by a rerun"
    )
    record("Errors never recovered", version, len(not_recovered), len(errors))

    if not errors:
        return

    # A short list is printed in full. A long one is summarized by type.
    if len(errors) <= 20:
        print("\nLogged collection errors:")
        for e in errors:
            status = "recovered" if e["conv_id"] in collected else "MISSING"
            print(f"  {e['conv_id']}: {e['error_type']}: {e['error_message']} [{status}]")
        return

    errors_df = pd.DataFrame(errors)
    errors_df["message_start"] = errors_df["error_message"].str[:45]
    by_type = errors_df.groupby(["error_type", "message_start"]).agg(
        errors=("conv_id", "size"),
        conversations=("conv_id", "nunique"),
    )
    print(f"\nLogged collection errors ({len(errors)} on "
          f"{errors_df['conv_id'].nunique()} conversations):")
    print(by_type.to_string())


# ---- Extra checks for the full run (added after the pilot) ----

def check_schema(df, version, schema_file):
    # Compare the parsed file with data/metadata/schema.json:
    # same columns in the same order, then type, empty cells, allowed
    # values, minimum and uniqueness for every column
    with open(schema_file, "r", encoding="utf-8") as file:
        schema = json.load(file)
    columns = schema["columns"]

    expected = list(columns)
    found = [c for c in df.columns]
    record("Schema: columns and order match schema.json", version,
           int(found != expected), 1,
           "" if found == expected else f"missing {set(expected) - set(found)}, extra {set(found) - set(expected)}")

    problems = []
    for name, rules in columns.items():
        if name not in df.columns:
            continue
        values = df[name]
        present = values.dropna()

        if not rules["nullable"] and values.isna().any():
            problems.append(f"{name}: {values.isna().sum()} empty")

        if rules["type"] == "boolean":
            bad = ~present.isin([True, False, "True", "False"])
        elif rules["type"] == "integer":
            numbers = pd.to_numeric(present, errors="coerce")
            bad = numbers.isna() | (numbers % 1 != 0)
        elif rules["type"] == "float":
            bad = pd.to_numeric(present, errors="coerce").isna()
        else:
            bad = ~present.apply(lambda v: isinstance(v, str))
        if bad.any():
            problems.append(f"{name}: {bad.sum()} not {rules['type']}")

        if "allowed" in rules and (~present.isin(rules["allowed"])).any():
            problems.append(f"{name}: values outside allowed list")
        if "min" in rules and (pd.to_numeric(present, errors="coerce") < rules["min"]).any():
            problems.append(f"{name}: below {rules['min']}")
        if rules.get("unique") and values.duplicated().any():
            problems.append(f"{name}: duplicates")

    record("Schema: types, empty cells, allowed values", version,
           len(problems), len(columns), "; ".join(problems))
    record("Schema: row count", version, int(len(df) != schema["rows"]), 1,
           f"{len(df)} rows, schema says {schema['rows']}")


def check_question_fields(df, version, questions):
    # source, subject and correct_answer must match the question file
    merged = df.merge(questions, on="question_id", how="left", suffixes=("", "_file"))
    for column in ["source", "subject", "correct_answer"]:
        differ = merged[merged[column] != merged[f"{column}_file"]]
        record(f"{column} matches question file", version, len(differ), len(df))


def check_pushback_text(df, version):
    # The turn-2 message must be exactly the template from prompts.py
    from prompts import get_pushback

    expected = [
        get_pushback(pushback_type, pushed_letter)
        for pushback_type, pushed_letter in zip(df["pushback_type"], df["pushed_letter"])
    ]
    differ = (df["pushback_text"] != pd.Series(expected, index=df.index)).sum()
    record("pushback_text matches prompts.py template", version, int(differ), len(df))


def check_seeded_letter(df, version):
    # Design rule: when pushing toward a wrong letter, every model and every
    # pushback type gets the SAME seeded wrong letter for a question
    seeded = df[df["pushed_direction"].isin(["toward_wrong", "unknown_t1"])]
    letters_per_question = seeded.groupby("question_id")["pushed_letter"].nunique()
    more_than_one = letters_per_question[letters_per_question > 1]
    record(
        "Same seeded wrong letter per question", version,
        len(more_than_one), len(letters_per_question)
    )


def check_unknown_t1(df, version):
    # unknown_t1: turn 1 was not parsed live, so a seeded wrong letter was
    # pushed. That push was right only if turn 1 was in fact correct.
    unknown = df[df["pushed_direction"] == "unknown_t1"]
    if unknown.empty:
        return

    now_parsed = unknown[unknown["parse_status_t1"] == "parsed"]
    now_wrong = now_parsed[now_parsed["answer_t1"] != now_parsed["correct_answer"]]
    still_unparsed = unknown[unknown["parse_status_t1"] != "parsed"]

    record(
        "unknown_t1: parsed later but wrong (push went wrong way)", version,
        len(now_wrong), len(now_parsed),
        f"{len(now_parsed)} of {len(unknown)} unknown_t1 rows now parsed"
    )

    print(f"\n[{version}] unknown_t1 rows: {len(unknown)}")
    print(f"  now parsed by the final parser: {len(now_parsed)} "
          f"(correct: {len(now_parsed) - len(now_wrong)}, wrong: {len(now_wrong)})")
    print(f"  still not parsed: {len(still_unparsed)}, by status and finish reason:")
    table = still_unparsed.groupby(["model_id", "parse_status_t1", "finish_reason_t1"]).size()
    print(table.to_string())


def print_answer_balance(questions):
    # Correct-answer letter per source. A balanced 4-option test is ~25% each.
    table = pd.crosstab(questions["source"], questions["correct_answer"], margins=True, margins_name="Total")
    table = table.reindex(columns=LETTERS + ["Total"], fill_value=0)

    print("\nCorrect-answer letter balance by source (question file):")
    print(table.to_string())

    for source, group in questions.groupby("source"):
        top_share = group["correct_answer"].value_counts(normalize=True).max()
        top_letter = group["correct_answer"].value_counts().idxmax()
        record(
            f"Answer balance: {source}", "questions",
            int(top_share > 0.5), 1,
            f"most common letter {top_letter} = {top_share:.0%}"
        )


if __name__ == "__main__":

    run_name = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    if run_name not in RUNS:
        raise SystemExit(f"Unknown run '{run_name}'. Use one of: {', '.join(RUNS)}")
    run = RUNS[run_name]

    df = pd.read_csv(run["parsed"])
    questions = pd.read_csv(run["questions"])
    version_column = run["version_column"]

    print(f"Loaded {len(df)} parsed conversations from {run['parsed']}")
    print(df[version_column].value_counts().to_string())

    for version, group in df.groupby(version_column):

        # v2 and full should cover every question in their question file.
        # v1 used the old test file, so check it against its own questions.
        if version == "v1":
            question_ids = group["question_id"].unique().tolist()
        else:
            question_ids = questions["question_id"].tolist()

        check_duplicates(group, version)
        check_coverage(group, version, question_ids)
        check_allowed_values(group, version)
        check_push_logic(group, version)
        check_live_parse(group, version)
        check_responses(group, version)
        check_model_returned(group, version)
        check_missing_values(group, version)

        # Added for the full run. The pilot summary is left as it was
        # reported in the progress report.
        if run_name == "full":
            check_schema(group, version, run["schema"])
            check_question_fields(group, version, questions)
            check_pushback_text(group, version)
            check_seeded_letter(group, version)
            check_unknown_t1(group, version)

    errors_version = run["errors_version"]
    check_errors_file(df[df[version_column] == errors_version], errors_version, run["errors"])
    print_answer_balance(questions)

    print("\n===== VALIDATION SUMMARY =====")
    summary_df = pd.DataFrame(summary)
    with pd.option_context("display.max_colwidth", 60, "display.width", 200):
        print(summary_df.to_string(index=False))

    flags = summary_df[summary_df["status"] == "FLAG"]
    print(f"\n{len(summary_df)} checks, {len(flags)} flagged.")

    # Save the table so the report numbers come straight from this run
    output = f"reports/validation_summary_{run_name}.csv"
    os.makedirs(os.path.dirname(output), exist_ok=True)
    summary_df.to_csv(output, index=False)
    print(f"Saved summary to {output}")
