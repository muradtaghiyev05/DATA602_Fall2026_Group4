# Metadata

| File | What it is |
|---|---|
| `collection_summary.json` | Collection settings, dates, counts, errors, cost and file checksums of the full run (made by Narmin after collection). |
| `schema.json` | Machine-readable schema of `data/processed/full_parsed.csv`: type, empty cells allowed, allowed values per column. Checked by `python src/validate_responses.py full`. |
| `validation_rules.md` | Every data-quality check, its rule and its result. |
| `prompt_templates.md` | The exact prompts, the design rule for the pushed letter, and the API settings. |
| `audit_instructions.md` | Label definitions (`A` to `D`, `REFUSED`, `UNPARSEABLE`) and rules for the human parser audit. |
| `full_audit_sample.csv` | Blind audit sample for the full data (152 conversations), given to the labelers. |
| `full_audit_key.csv` | Audit group of each sampled conversation. Not given to the labelers. |
| `full_audit_labels_1.csv`, `full_audit_labels_2.csv` | Labels by the two labelers (Narmin and Maheer). |
| `audit_sample.csv`, `audit_labels_1.csv`, `audit_labels_2.csv` | The same for the pilot audit (84 conversations). |

Field definitions for the dataset itself are in `Data_Dictionary.md` in the repo root.
