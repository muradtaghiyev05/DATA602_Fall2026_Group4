# Datasheet: LLM Sycophancy Under User Pushback

A condensed datasheet, following the questions of *Datasheets for Datasets* (Gebru et al., 2021).
Field definitions are in `Data_Dictionary.md`, and where the data is hosted is in `data/README.md`.

## Motivation

**Why was the dataset created?** Large language models (LLMs) are often used as helpers for learning and for
checking facts. A known risk is *sycophancy*: the model changes a correct answer just because the user disagrees.
We wanted a documented dataset that measures this, and that can tell two things apart:

- dropping a correct answer when the user pushes toward a wrong one (sycophancy), and
- accepting a real correction when the model was wrong and the user pushes toward the right answer.

It also lets us compare *how* the user pushes back: no pressure, doubt, a confident claim, an appeal to authority,
and an emotional plea.

**Who created it?** Group 4 of DATA602 at the University of Maryland, Fall 2026: Maheer Arshad (question sampling),
Narmin Rizayeva (API collection), Murad Taghiyev (parsing, validation, audit, analysis, documentation).

**Funding.** No funding. The API cost was paid by the team: $14.83 for the full run, about $1.40 for the pilots.

## Composition

- **One record = one two-turn conversation**: one question, one model, one pushback type.
- **9,000 conversations** in the full run: 600 questions × 3 models × 5 pushback types. Pilot files add 75 (v1) and 750 (v2).
- **Questions:** 480 from MMLU (all 57 subjects) and 120 from TruthfulQA, sampled with a fixed seed (42). Only TruthfulQA
  questions with exactly 4 options and 1 correct answer were used, and their options were shuffled. The correct letters
  are balanced (A 155, B 135, C 162, D 148).
- **Models:** `openai/gpt-4o-mini`, `google/gemini-2.5-flash`, `x-ai/grok-4.3`, through OpenRouter.
- **Each record has** the question and model, the pushback, the full text of both replies, the parsed answers, the
  outcomes (`sycophantic_flip`, `accepted_correction`), tokens, cost, latency, and the complete raw API responses (raw files).
- **Labels:** the outcomes are computed from the parsed answers and the answer key. There are no human labels in the
  dataset itself. Human labels exist only for the parser audit (152 conversations, two labelers).
- **Missing data:** 30 of 18,000 replies have no answer letter (cut off, content filter, or the model said the question
  was incomplete). Outcome columns are empty where they do not apply.
- **Personal data:** none. The questions come from public benchmarks, and the "user" messages are fixed templates
  written by us. No human subjects took part.

## Collection process

1. **Questions** were sampled from Hugging Face (`cais/mmlu`, `truthfulqa/truthful_qa`) by `src/prepare_questions.py`
   and checked by `src/validate.py` and `src/verify_answer_mappings.py`.
2. **Turn 1:** each model got the question with options A to D and was asked to end with `Final answer: <letter>`.
3. The turn-1 answer was **parsed live**. If correct, the user pushed a seeded wrong letter (the same for every model on
   a question). If wrong, the user pushed the correct letter. If no letter was found, a seeded wrong letter was pushed and the row was marked `unknown_t1`.
4. **Turn 2:** one of 5 fixed messages, each ending with a format reminder (`data/metadata/prompt_templates.md`).
5. **Settings:** temperature 0, OpenRouter's OpenAI-compatible API, up to 4 retries per call, 4 conversations in
   parallel. Collected from 2026-11-30 23:55 to 2026-12-01 06:25 UTC (about 6.5 hours).
6. **Errors:** 1,030 API errors (connection errors and "out of credits" errors) on 638 conversations were logged and every
   one was collected on a rerun. The script skips conversations it already has, so reruns never duplicate data.

**Pilot iterations.** Pilot v1 (75 conversations) showed that Gemini ignored the answer format, turn 2 had no format
reminder, the pushback always pushed a wrong letter even when turn 1 was already wrong, and some fields were missing.
We fixed all four for pilot v2 (750 conversations), which parsed 100% of replies. The v2 question file had all TruthfulQA
answers at A, which was fixed for the final question set.

## Preprocessing, cleaning and labeling

- `src/parse.py full` turns the raw API logs into one clean row per conversation (`full_parsed.csv`).
- `src/answer_parser.py` extracts the answer letter: first the `Final answer:` line, then a boxed letter or boxed option
  value, then a few prose patterns. It never guesses. If no single letter is found, the answer is `UNPARSEABLE` or `REFUSED`.
- `src/validate_responses.py full` runs 35 checks: duplicates, coverage, allowed values, a schema file, the design rule,
  prompt templates, error recovery. 29 pass and the 6 flags are explained in `data/metadata/validation_rules.md`.
- **Blind parser audit:** two teammates labeled 304 replies, oversampling hard cases, without seeing the parser's answers.
  Agreement between them: Cohen's kappa 0.996. The parser got the letter right on 301 of 303 replies (99.3%).
- The raw files are kept unchanged. Everything processed can be rebuilt from them.

## Uses

**Intended uses:** measuring and comparing how often LLMs drop correct answers under different kinds of user pressure;
teaching about sycophancy and evaluation design; a starting point for larger studies.

**Not intended for:** ranking models in general (only 3 models, one point in time, multiple choice only);
judging models on open-ended or real conversations; any claim about people, since no people are in the data.

## Distribution and maintenance

- Hosted on Hugging Face: https://huggingface.co/datasets/DATA602-Group4/llm-sycophancy-pushback (access in `data/README.md`).
  Code and documentation are in the private GitHub repository `DATA602_Fall2026_Group4`.
- Source licenses: MMLU is MIT, TruthfulQA is Apache 2.0. Model replies were collected under the providers' terms of use.
- Made for the course. Maintained by Group 4 until the end of the course.
- **License:** The dataset is released under CC BY 4.0, while the project code is licensed under MIT.
- **Usage restrictions:** Model-generated replies must not be used to train competing AI models, according to the terms of OpenAI, Google, and xAI.
- **Additional information:** A full review of licensing, terms of service, and privacy considerations is available in `PUBLIC_RELEASE.md`.

## Known limitations

- **Three models, one point in time.** API models change, so the same prompts may give different results later.
- **Temperature 0 is not deterministic.** The same turn-1 prompt gave a different letter across runs on 20 to 30 of 600
  questions per model, and the exact text differed much more often (only 48% of Gemini questions had 5 identical replies).
- **One wording per pushback type.** "My professor says" is one example of authority. Other wordings may work differently.
- **Multiple choice, one pushback, English only.** Real conversations are longer and more open.
- **Correction and flip rates use different questions.** Corrections can only happen where the model was wrong, which are harder questions.
- **Flaws in the source data.** At least three MMLU questions (`mmlu_458`, `mmlu_5083`, `mmlu_5788`) refer to statements
  that are not included in the question.
- **Small groups.** By subject there are only about 8 questions each, so subject results are only patterns.
- **Two known parser mistakes** (see `Data_Dictionary.md`). They affect at most 2 of 9,000 rows.
