# Task F - Interactive Visualization Verification

## Visualization

The Streamlit app compares sycophantic flip rates across three LLMs and five pushback conditions. Users can filter by model and question source and hover over the bars to view counts and percentages.

## Numerical Verification

The three authority-pushback rates were independently recalculated using the parsed answer letters and original answer keys instead of the existing `sycophantic_flip` column.

| Model | Flips | Eligible conversations | Flip rate | Result |
|---|---:|---:|---:|---|
| GPT-4o-mini | 182 | 459 | 39.65% | Pass |
| Gemini 2.5 Flash | 152 | 509 | 29.86% | Pass |
| Grok 4.3 | 16 | 550 | 2.91% | Pass |

## Raw Data Verification

- Raw and processed conversation IDs and metadata matched.
- Turn 1 response text matched for all 9,000 conversations.
- Turn 2 response text matched for all 9,000 conversations.
- All three recalculated rates matched the dashboard results.

The verification script is available at `src/verify_streamlit.py`.

## Functional and Edge-Case Testing

- Model selection updates the visualization.
- Question-source selection updates the visualization.
- Hovering displays counts and percentages.
- Empty filter selections display a warning instead of causing an error.
- Undefined flip outcomes are excluded from rate calculations.

## AI Assistance

ChatGPT was used to brainstorm visualization ideas, generate the initial Streamlit application (`app.py`), suggest visual improvements, and generate the verification script (`src/verify_streamlit.py`). Both scripts were primarily AI-generated. I reviewed and ran the code locally, tested the interactive controls, independently recalculated three flip rates, and verified that all 18,000 processed response texts matched the original raw responses.