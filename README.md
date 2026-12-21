# finllm: post-training a small model for financial numerical reasoning

Fine-tune an open model (Qwen3-4B) on [FinQA](https://github.com/czyssrs/FinQA)
(questions over earnings reports that need arithmetic) in three stages, and measure what each added:

| Version | Stage | Accuracy |
|---|---|---|
| Base | none | 69.9% (strict 67.0%), n=1147 |
| + SFT | supervised fine-tuning (LoRA) | _Phase 2_ |
| + DPO | preference tuning | _Phase 3_ |
| + GRPO | reinforcement learning, verifiable reward | _Phase 4_ |

Status: Phase 1 done (baseline); Phase 2 (SFT) in progress. Results are filled in as phases finish.

Accuracy = within 0.5% of either FinQA label (the computed `exe_ans` or the human-written answer);
strict = official `exe_ans` only. The two labels disagree on about 12% of questions
(12 of the first 100 dev rows), so both are reported. The lenient rule was chosen after reading
dev failures, before any training, and applies equally to every model version.
All rows are scored on the official FinQA test split (1,147 questions), run once per model version.

## Layout
- `src/finllm/data.py` official FinQA splits -> examples
- `src/finllm/prompt.py` one prompt format for every stage
- `src/finllm/scorer.py` answer parsing and scoring (rules in the docstring)
- `notebooks/` Colab notebooks, run on a free GPU
- `tests/` run `pip install -e ".[dev]" && python -m pytest`

## Rules of the project
Decisions use the dev split; the test split is scored once per model version for the final table.
Never commit keys: `.env` is git-ignored, `.env.example` stays blank.