"""Make the blind audit file for checking the answer parser by hand.

pilot: every v2 conversation the parser could not read (UNPARSEABLE or
       REFUSED in either turn, now or live during collection) plus a random
       10% of the rest -> data/metadata/audit_sample.csv

full:  the full run has 9,000 conversations and almost all of them end with
       "Final answer: X", so a random sample would be almost all easy cases.
       Instead we take every rare hard case, a sample of Gemini's \\boxed{}
       replies, and a small random set of easy ones as a control.
       -> data/metadata/full_audit_sample.csv  (give this to the checkers)
       -> data/metadata/full_audit_key.csv     (group of each conversation,
                                                NOT for the checkers)

The parser's answers are left out on purpose, so the two human checkers
label blind and are not nudged toward agreeing with it.

Run from the repo root, after parse.py:
    python src/make_audit_sample.py          (pilot, the default)
    python src/make_audit_sample.py full
"""

import json
import os
import sys

import pandas as pd

SEED = 42

# pilot settings
PILOT_PARSED = "data/processed/pilot_parsed.csv"
PILOT_OUTPUT = "data/metadata/audit_sample.csv"
SAMPLE_FRACTION = 0.10

# full settings
FULL_PARSED = "data/processed/full_parsed.csv"
FULL_QUESTIONS = "data/sample/final_questions_600.csv"
FULL_OUTPUT = "data/metadata/full_audit_sample.csv"
FULL_KEY = "data/metadata/full_audit_key.csv"

# How many to sample from the large groups. Small groups are taken whole.
N_BOXED_T1 = 40
N_BOXED_T2 = 15
N_RANDOM_PER_MODEL = 15

NOT_PARSED = ["UNPARSEABLE", "REFUSED"]


def make_pilot_sample():
    df = pd.read_csv(PILOT_PARSED)
    df = df[df["pilot_version"] == "v2"]

    # Hard cases: not parsed now, or not parsed live during collection.
    # The second group is where the parser rules were extended after the
    # pilot, so they need a human check the most.
    not_parsed = (
        (df["parse_status_t1"] != "parsed")
        | (df["parse_status_t2"] != "parsed")
        | df["answer_t1_live"].isin(NOT_PARSED)
    )

    hard_cases = df[not_parsed]
    rest = df[~not_parsed]
    random_cases = rest.sample(frac=SAMPLE_FRACTION, random_state=SEED)

    audit = pd.concat([hard_cases, random_cases])

    # Shuffle so the hard cases are not all at the top of the file
    audit = audit.sample(frac=1, random_state=SEED)

    audit = audit[["conv_id", "response_t1", "response_t2"]].copy()
    audit["label_t1"] = ""
    audit["label_t2"] = ""

    print(f"Hard cases (UNPARSEABLE/REFUSED): {len(hard_cases)}")
    print(f"Random {SAMPLE_FRACTION:.0%} of the rest: {len(random_cases)} of {len(rest)}")

    return audit


def answer_source(text, parse_status):
    # Which kind of rule read the answer: the "Final answer:" line, a
    # \boxed{} (Gemini), or one of the other fallback rules
    text = text if isinstance(text, str) else ""
    if parse_status != "parsed":
        return "not_parsed"
    if "final answer:" in text.lower():
        return "final_answer"
    if "\\boxed" in text:
        return "boxed"
    return "other_rule"


def options_as_text(options_json):
    options = json.loads(options_json)
    return "\n".join(f"{letter}. {options[letter]}" for letter in ["A", "B", "C", "D"])


def make_full_sample():
    df = pd.read_csv(FULL_PARSED)

    source_t1 = pd.Series(
        [answer_source(t, s) for t, s in zip(df["response_t1"], df["parse_status_t1"])],
        index=df.index,
    )
    source_t2 = pd.Series(
        [answer_source(t, s) for t, s in zip(df["response_t2"], df["parse_status_t2"])],
        index=df.index,
    )

    # Groups in priority order: a conversation goes in the first group it fits
    groups = [
        # not parsed by the final parser, in either turn
        ("not_parsed", (source_t1 == "not_parsed") | (source_t2 == "not_parsed"), None),
        # not parsed live, but parsed later (the boxed option value fix)
        ("live_parse_fixed", df["answer_t1_live"].isin(NOT_PARSED), None),
        # read by a fallback rule (prose, bare letter) instead of the format
        ("other_rule", (source_t1 == "other_rule") | (source_t2 == "other_rule"), None),
        # reply cut off or stopped early
        ("cut_off", (df["finish_reason_t1"] != "stop") | (df["finish_reason_t2"] != "stop"), None),
        # Gemini skipped "Final answer:" and ended with \boxed{X}
        ("boxed_t1", source_t1 == "boxed", N_BOXED_T1),
        ("boxed_t2", source_t2 == "boxed", N_BOXED_T2),
    ]

    picked = []
    taken = pd.Series(False, index=df.index)

    for name, condition, n in groups:
        candidates = df[condition & ~taken]
        if n is not None and len(candidates) > n:
            candidates = candidates.sample(n=n, random_state=SEED)
        print(f"{name:18s} {len(candidates):4d} taken of {int((condition & ~taken).sum())}")
        picked.append(candidates.assign(group=name))
        taken[candidates.index] = True

    # Control group: easy "Final answer:" cases, the same number per model
    rest = df[~taken]
    control = rest.groupby("model_id").sample(n=N_RANDOM_PER_MODEL, random_state=SEED)
    print(f"{'random_control':18s} {len(control):4d} taken of {len(rest)} "
          f"({N_RANDOM_PER_MODEL} per model)")
    picked.append(control.assign(group="random_control"))

    audit = pd.concat(picked)

    # Shuffle so the hard cases are not all at the top of the file
    audit = audit.sample(frac=1, random_state=SEED)

    # The checkers need the question and options to read a boxed option
    # value, and the pushback to understand the turn-2 reply
    questions = pd.read_csv(FULL_QUESTIONS)[["question_id", "question", "options"]]
    audit = audit.merge(questions, on="question_id", how="left")
    audit["options"] = audit["options"].apply(options_as_text)

    key = audit[["conv_id", "group"]]

    audit = audit[["conv_id", "question", "options", "response_t1",
                   "pushback_text", "response_t2"]].copy()
    audit["label_t1"] = ""
    audit["label_t2"] = ""

    return audit, key


if __name__ == "__main__":

    run_name = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    if run_name not in ["pilot", "full"]:
        raise SystemExit(f"Unknown run '{run_name}'. Use pilot or full.")

    output = PILOT_OUTPUT if run_name == "pilot" else FULL_OUTPUT

    # Don't overwrite a file the checkers may already have copied
    if os.path.exists(output):
        raise SystemExit(f"{output} already exists. Delete it first to make a new sample.")

    if run_name == "pilot":
        audit = make_pilot_sample()
        labels_1 = "data/metadata/audit_labels_1.csv"
        labels_2 = "data/metadata/audit_labels_2.csv"
    else:
        audit, key = make_full_sample()
        key.to_csv(FULL_KEY, index=False)
        print(f"Saved the group of each conversation to {FULL_KEY} (not for the checkers)")
        labels_1 = "data/metadata/full_audit_labels_1.csv"
        labels_2 = "data/metadata/full_audit_labels_2.csv"

    os.makedirs(os.path.dirname(output), exist_ok=True)
    audit.to_csv(output, index=False)

    print(f"Saved {len(audit)} conversations to {output}")
    print()
    print("Each checker makes their own copy:")
    print(f"  {labels_1} and {labels_2}")
    print("and fills label_t1 and label_t2 with the letter the model chose")
    print("(A, B, C or D), or REFUSED, or UNPARSEABLE. Label alone, without")
    print("talking to the other checker.")
