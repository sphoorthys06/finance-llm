# finllm: post-training a small model for financial numerical reasoning

Fine-tune an open model (Qwen3-4B) on [FinQA](https://github.com/czyssrs/FinQA)
(questions over earnings reports that need arithmetic) in three stages, and measure what each added:

| Version | Stage | Accuracy |
|---|---|---|
| Base | none | _Phase 1_ |
| + SFT | supervised fine-tuning (LoRA) | _Phase 2_ |
| + DPO | preference tuning | _Phase 3_ |
| + GRPO | reinforcement learning, verifiable reward | _Phase 4_ |

Status: Phase 0 and 1 (data, prompt, scorer, baseline notebook). Results are filled in as phases finish.

## Layout
- `src/finllm/data.py` official FinQA splits -> examples
- `src/finllm/prompt.py` one prompt format for every stage
- `src/finllm/scorer.py` answer parsing and scoring (rules in the docstring)
- `notebooks/` Colab notebooks, run on a free GPU
- `tests/` run `pip install -e ".[dev]" && python -m pytest`

## Rules of the project
Decisions use the dev split; the test split is scored once per model version for the final table.
Never commit keys: `.env` is git-ignored, `.env.example` stays blank.
