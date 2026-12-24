# finllm: post-training a small model for financial numerical reasoning

Fine-tune an open model (Qwen3-4B) on [FinQA](https://github.com/czyssrs/FinQA)
(questions over earnings reports that need arithmetic) in three stages, and measure what each added:

| Version | Stage | Dev, first 300 questions | Test, all 1,147 |
|---|---|---|---|
| Base Qwen3-4B | none | 71.7% (strict 68.3%) | 69.9% (strict 67.0%) |
| + SFT | supervised fine-tuning (LoRA), supporting facts then steps | 74.0% (strict 70.3%) | _Phase 5_ |
| + SFT + DPO | preference tuning, synthetic wrong answers | 70.7% (strict 67.0%) | not run: it hurt on dev |
| + SFT + GRPO | reinforcement learning, verifiable reward | 76.0% (strict 72.7%) | _Phase 5_ |

Dev numbers use 300 questions, so differences of 2 to 3 points are within noise; the test split settles it.
The first SFT attempt (bare arithmetic steps, no supporting facts) did not beat the base model on dev.
DPO with synthetic wrong answers made the model worse (a negative result, kept in the table on purpose):
the preference task was too easy (held-out preference accuracy 98%) and the format rate fell to 97.3%.

Status: Phases 1 to 4 done; Phase 5 (full test evaluation) and the demo UI remain.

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