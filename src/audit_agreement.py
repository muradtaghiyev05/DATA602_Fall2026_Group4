"""Compare two human-labeled audit files with the parser.

Reports:
- parser accuracy against each checker, and against the cases where
  both checkers agree
- Cohen's kappa between the two checkers (agreement beyond chance)
- every disagreement, so we can look at it

For the full run it also reports parser accuracy per audit group
(not_parsed, boxed_t1, random_control, ...) from full_audit_key.csv.

Run from the repo root, after both checkers filled their copies:
    python src/audit_agreement.py                 (pilot, the default)
    python src/audit_agreement.py full
    python src/audit_agreement.py path/to/labels_1.csv path/to/labels_2.csv
    python src/audit_agreement.py full path/to/labels_1.csv path/to/labels_2.csv
"""

import os
import sys

import pandas as pd
from sklearn.metrics import cohen_kappa_score

# Each run: parsed file, which version to keep (None = all rows),
# the two label files, and the audit group key (None for the pilot)
RUNS = {
    "pilot": {
        "parsed": "data/processed/pilot_parsed.csv",
        "version": ("pilot_version", "v2"),
        "labels_1": "data/metadata/audit_labels_1.csv",
        "labels_2": "data/metadata/audit_labels_2.csv",
        "key": None,
    },
    "full": {
        "parsed": "data/processed/full_parsed.csv",
        "version": None,
        "labels_1": "data/metadata/full_audit_labels_1.csv",
        "labels_2": "data/metadata/full_audit_labels_2.csv",
        "key": "data/metadata/full_audit_key.csv",
    },
}

ALLOWED_LABELS = ["A", "B", "C", "D", "REFUSED", "UNPARSEABLE"]


def load_labels(path):
    labels = pd.read_csv(path, dtype=str, keep_default_na=False)

    # One row per (conversation, turn), so both turns are scored together
    long = pd.concat([
        labels[["conv_id", "label_t1"]].rename(columns={"label_t1": "label"}).assign(turn="t1"),
        labels[["conv_id", "label_t2"]].rename(columns={"label_t2": "label"}).assign(turn="t2"),
    ])
    long["label"] = long["label"].str.strip().str.upper()

    blank = (long["label"] == "").sum()
    bad = long[(long["label"] != "") & ~long["label"].isin(ALLOWED_LABELS)]

    if blank:
        print(f"WARNING: {path} has {blank} empty labels. They are left out.")
    if len(bad):
        print(f"WARNING: {path} has labels that are not allowed, left out:")
        print(bad.to_string(index=False))

    return long[long["label"].isin(ALLOWED_LABELS)]


def load_parser_answers(run):
    parsed = pd.read_csv(run["parsed"])
    if run["version"] is not None:
        column, value = run["version"]
        parsed = parsed[parsed[column] == value]

    return pd.concat([
        parsed[["conv_id", "answer_t1"]].rename(columns={"answer_t1": "parser"}).assign(turn="t1"),
        parsed[["conv_id", "answer_t2"]].rename(columns={"answer_t2": "parser"}).assign(turn="t2"),
    ])


if __name__ == "__main__":

    # Optional run name first, then optional two label file paths
    args = sys.argv[1:]
    run_name = "pilot"
    if args and args[0] in RUNS:
        run_name = args.pop(0)
    run = RUNS[run_name]

    path_1 = args[0] if len(args) >= 2 else run["labels_1"]
    path_2 = args[1] if len(args) >= 2 else run["labels_2"]

    for path in [path_1, path_2]:
        if not os.path.exists(path):
            raise SystemExit(f"{path} not found. Both checkers must fill in their copy first.")

    checker_1 = load_labels(path_1).rename(columns={"label": "checker_1"})
    checker_2 = load_labels(path_2).rename(columns={"label": "checker_2"})
    parser = load_parser_answers(run)

    # Only items both checkers labeled
    merged = checker_1.merge(checker_2, on=["conv_id", "turn"])
    merged = merged.merge(parser, on=["conv_id", "turn"], how="left")

    missing_parser = merged["parser"].isna().sum()
    if missing_parser:
        print(f"WARNING: {missing_parser} labeled items have no parser answer "
              f"(conv_id not in {run['parsed']}).")
        merged = merged[merged["parser"].notna()]

    n = len(merged)
    print(f"Labeled by both checkers: {n} replies "
          f"from {merged['conv_id'].nunique()} conversations")

    # Agreement between the two humans
    agree = merged["checker_1"] == merged["checker_2"]
    kappa = cohen_kappa_score(merged["checker_1"], merged["checker_2"])

    print("\n===== CHECKER AGREEMENT =====")
    print(f"Raw agreement: {agree.mean():.1%} ({agree.sum()}/{n})")
    print(f"Cohen's kappa: {kappa:.3f}")

    # Parser against the humans
    acc_1 = (merged["parser"] == merged["checker_1"]).mean()
    acc_2 = (merged["parser"] == merged["checker_2"]).mean()

    consensus = merged[agree]
    acc_consensus = (consensus["parser"] == consensus["checker_1"]).mean()

    print("\n===== PARSER ACCURACY =====")
    print(f"vs checker 1:  {acc_1:.1%}")
    print(f"vs checker 2:  {acc_2:.1%}")
    print(f"vs consensus:  {acc_consensus:.1%} "
          f"(on {len(consensus)} replies where both checkers agree)")

    # For the analysis only the letter matters: REFUSED and UNPARSEABLE are
    # both "no letter" and both are dropped from every rate. So also count
    # how often the parser gets the letter (or "no letter") right.
    def letter_or_none(labels):
        return labels.where(labels.isin(["A", "B", "C", "D"]), "NO_LETTER")

    letter_right = letter_or_none(consensus["parser"]) == letter_or_none(consensus["checker_1"])
    print(f"letter-level:  {letter_right.mean():.1%} "
          f"({letter_right.sum()}/{len(consensus)}, REFUSED and UNPARSEABLE counted as the same)")

    print("\nParser vs consensus, by turn:")
    for turn, group in consensus.groupby("turn"):
        turn_acc = (group["parser"] == group["checker_1"]).mean()
        print(f"  {turn}: {turn_acc:.1%} (n={len(group)})")

    # Full run: how well does the parser do on each kind of case?
    if run["key"] is not None:
        key = pd.read_csv(run["key"])
        by_group = consensus.merge(key, on="conv_id", how="left")
        by_group["correct"] = by_group["parser"] == by_group["checker_1"]

        print("\nParser vs consensus, by audit group:")
        table = by_group.groupby("group")["correct"].agg(["sum", "count"])
        table["accuracy"] = (table["sum"] / table["count"]).map("{:.1%}".format)
        table = table.rename(columns={"sum": "parser_right", "count": "replies"})
        print(table.to_string())

    # Show every disagreement so we can decide who was right
    disagreements = merged[~agree | (merged["parser"] != merged["checker_1"])]
    if len(disagreements):
        print(f"\n===== DISAGREEMENTS ({len(disagreements)}) =====")
        print(disagreements[["conv_id", "turn", "checker_1", "checker_2", "parser"]]
              .sort_values(["conv_id", "turn"]).to_string(index=False))
