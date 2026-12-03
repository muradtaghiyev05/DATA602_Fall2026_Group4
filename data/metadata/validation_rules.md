# Validation rules

We check the data in three layers. Every check is a script, so anyone can rerun it.

| Layer | Script | What it checks |
|---|---|---|
| 1. Question file | `src/validate.py`, `src/verify_answer_mappings.py` | the 600 input questions |
| 2. Parsed responses | `src/validate_responses.py full` | the 9,000 conversations in `full_parsed.csv` |
| 3. Parser vs. humans | `src/audit_agreement.py full` | the answer parser, against two blind human labelers |

## 1. Question file (`data/sample/final_questions_600.csv`)

- `validate.py`: no missing values, no duplicate question IDs or question texts, every question has exactly the options
  A to D, every `correct_answer` is one of A to D, counts per source and subject, and the correct-answer letter balance per source.
- `verify_answer_mappings.py`: after shuffling the TruthfulQA options, `correct_answer` still points to the right option text in the source dataset.

## 2. Parsed responses (`data/processed/full_parsed.csv`)

Run `python src/validate_responses.py full`. A check **passes** when it finds 0 problems and is **flagged** otherwise.
The results are saved to `reports/validation_summary_full.csv`.

| Check | Rule | Result (full run) |
|---|---|---|
| Duplicate `conv_id` | every conversation ID appears once | pass |
| Coverage | every question × model × pushback type exists (600 × 3 × 5) | pass |
| Allowed values | `answer_t1`, `answer_t2`, `pushback_type`, `model_id`, `pushed_direction`, `correct_answer`, `pushed_letter` only contain allowed values | pass (7 checks) |
| Schema | columns, order, types, empty cells, allowed values, minimums, uniqueness and row count match `data/metadata/schema.json` | pass (3 checks) |
| Design rule, `toward_wrong` | the pushed letter is wrong and differs from the turn-1 answer | pass (7,568 rows) |
| Design rule, `toward_correct` | the pushed letter is the correct one | pass (1,399 rows) |
| Design rule, wrong turn 1 | every wrong turn-1 answer was pushed toward the correct letter | pass (1,399 rows) |
| Same seeded letter | on each question, every model and pushback type got the same wrong letter | pass (572 questions) |
| `unknown_t1` direction | rows pushed without a parsed turn 1 were in fact correct, so the push direction was right | pass (17 of 17 now parsed) |
| Pushback text | every turn-2 message equals the `src/prompts.py` template | pass |
| Question fields | `source`, `subject`, `correct_answer` match the question file | pass (3 checks) |
| `model_returned` | OpenRouter served the requested model | pass |
| Missing values | no empty cells in required columns | pass |
| Empty responses | no empty reply text in either turn | pass (2 checks) |
| Errors never recovered | every conversation in the error log was collected later | pass |
| Answer balance | no source has one correct letter above 50% | pass (2 checks) |
| `answer_t1_live` vs `answer_t1` | live and final parser agree | **flag, 17**: the boxed option value fix, expected |
| `finish_reason` not `stop`, turn 1 | replies ended normally | **flag, 5**: 4 cut off (`length`), 1 `content_filter` |
| `finish_reason` not `stop`, turn 2 | replies ended normally | **flag, 5**: 4 cut off, 1 `error` |
| Unparsed answer, turn 1 | a letter was found | **flag, 16**: 11 "question is incomplete", 4 cut off, 1 content filter |
| Unparsed answer, turn 2 | a letter was found | **flag, 14**: 8 "cannot answer", 5 cut off or error, 1 "The answer is still A" |
| Rows in `full_errors.jsonl` | no API errors | **flag, 1,030**: connection and credit errors, all recovered |

**Total: 35 checks, 29 pass, 6 flagged, every flag explained.** The flagged rows stay in the dataset:
their outcome columns are empty where they do not apply, so they are left out of the rates automatically.

The pilot has its own 47 checks (`python src/validate_responses.py`, saved to `reports/validation_summary_pilot.csv`).

## 3. Parser audit

Run `python src/audit_agreement.py full` after two people label `data/metadata/full_audit_sample.csv`
(rules in `data/metadata/audit_instructions.md`). The output is saved in `reports/audit_agreement_full.txt`.

| Measure | Result |
|---|---|
| Sample | 152 conversations, 304 replies, oversampling the hard cases |
| Agreement between the two labelers | 99.7%, Cohen's kappa 0.996 |
| Parser vs. labelers, exact label | 94.1% |
| Parser vs. labelers, letter only (`REFUSED` = `UNPARSEABLE`) | 99.3% (301 of 303) |

## Rules for empty cells

- A reply with no letter is never counted as a wrong answer.
- Outcome columns are empty where they do not apply (see `Data_Dictionary.md`). Drop empty rows before computing a rate.
