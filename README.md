# finllm: post-training a small model for financial numerical reasoning

Post-train an open model (Qwen3-4B) on [FinQA](https://github.com/czyssrs/FinQA)
(questions over earnings reports that need arithmetic) in three stages, and measure what each one added.

## Results

Scored on the official FinQA **test split (1,147 questions)**, which was not used for any decision.

| Model | Stage | Accuracy [95% CI] | Strict | Format rate | vs base (95% CI, McNemar p) |
|---|---|---|---|---|---|
| Base Qwen3-4B | none | 69.9% [67.2, 72.5] | 67.0% | 99.7% | |
| + SFT | LoRA fine-tuning, supporting facts then steps | 74.7% [72.1, 77.1] | 71.4% | 99.0% | +4.8 pts [+2.3, +7.4], p < 0.001 |
| + SFT + GRPO | reinforcement learning, verifiable reward | **77.0%** [74.5, 79.3] | 73.6% | 99.3% | +7.1 pts [+4.6, +9.6], p < 0.001 |
| + SFT + DPO | preference tuning, synthetic wrong answers | not run on test | | | hurt on dev (below) |

Accuracy by number of reasoning steps in the gold program (test):

| Model | 1 step (n=597) | 2 steps (n=407) | 3+ steps (n=84) | other (n=59) |
|---|---|---|---|---|
| Base | 70.9% | 73.7% | 54.8% | 55.9% |
| SFT | 79.4% | 77.4% | 56.0% | 35.6% |
| GRPO | 81.4% | 78.1% | 58.3% | 50.8% |

Development results (first 300 dev questions): base 71.7%, SFT 74.0%, DPO 70.7%, GRPO 76.0%.
Dev and test agree, so the dev decisions did not overfit.

### What the results say, and do not say
- SFT and GRPO both beat the base model by margins well outside sampling noise.
- **GRPO vs SFT was not tested.** The 2.3 point gap is smaller than the gain over base, and I have not run a paired test between those two, so I do not claim GRPO beats SFT.
- **DPO hurt** (dev: 71.7% to 70.7%, and the format rate fell from 100% to 97.3%). The synthetic wrong answers were too easy: held-out preference accuracy reached 98% and the loss collapsed to about 0.001, so the model over-fit a task that did not teach it arithmetic. It is kept in the table on purpose and was not carried to the test split.
- The first SFT attempt (bare arithmetic steps, no supporting facts) did not beat the base model on dev. Asking for the relevant facts first fixed that.
- **Gains are mostly on short questions.** Questions needing 3 or more steps stay near 58%, and the small "other" group got worse after SFT (55.9% to 35.6%, n=59) and only partly recovered. The model is far from human experts (about 91% on FinQA).
- The GRPO training reward (fraction correct per batch) was noisy and showed no clear upward trend over 80 updates, so I cannot say from the logs alone why GRPO helped.
- Intervals and p-values describe sampling noise only, not other sources of variation such as another training seed.

## How scoring works
Accuracy = within 0.5% (relative) or 0.01 (absolute) of either FinQA label: the computed `exe_ans`
or the human-written answer. Strict = official `exe_ans` only. The two labels disagree on about 12%
of questions, so both are reported. The lenient rule was chosen after reading dev failures, before
any training, and applies equally to every model. A reply with no `Final answer:` line counts as wrong
and as a format failure. Percent answers are accepted at either scale, so the scorer cannot detect a
percent-scale slip.

## Method
1. **Baseline.** Qwen3-4B, non-thinking mode, one fixed prompt, greedy decoding.
2. **SFT.** 5,931 of 6,251 training questions kept. Each solution is written by executing the gold program (supporting facts, then steps), and verified by the scorer; the rest have non-numeric answers or unsupported operations. LoRA r=16 on all linear layers, 4-bit QLoRA, 1 epoch, loss on answer tokens only.
3. **DPO.** Manual loop; reference log-probabilities precomputed from the SFT model; negatives built by corrupting the gold program.
4. **GRPO.** Manual on-policy loop starting from the SFT adapter: 4 samples per question, reward +1 correct, 0 wrong, -0.2 missing final answer, group-normalised advantages, no KL term, 80 updates.
5. **Evaluation.** Each adapter is attached to an fp16 base model and generates on the full test split; models are compared with Wilson intervals, a paired bootstrap and an exact McNemar test (`src/finllm/stats.py`, `analyze.py`).

The base model's test outputs were generated twice (different batch sizes in separate sessions); its accuracy was 69.9% both times.

## Layout
- `src/finllm/data.py` official FinQA splits to examples
- `src/finllm/prompt.py` one prompt format for every stage
- `src/finllm/scorer.py` answer parsing and scoring (rules in the docstring)
- `src/finllm/sft_data.py`, `dpo_data.py` training data builders
- `src/finllm/dpo.py`, `grpo.py` loss, reward and advantage helpers
- `src/finllm/stats.py`, `analyze.py` confidence intervals and significance tests
- `notebooks/` Colab notebooks: 01 baseline, 02 SFT, 03 DPO, 04 GRPO, 05 final evaluation
- `tests/` 70 tests for the pure-Python parts (data, scorer, helpers, statistics)

## Reproduce
```
pip install -e ".[dev]" && python -m pytest
```
Then run the notebooks in order on a Colab GPU (an A100 was used for training; a T4 works for evaluation
with a batch size of 4 or less). Adapters are saved to Google Drive between notebooks because the Colab
disk is erased on disconnect. The GPU training loops are not covered by unit tests; only the helpers are.

## Status
Phases 1 to 5 are done. Not done yet: a demo UI and publishing the adapters on Hugging Face.

## Rules of the project
Decisions use the dev split; the test split is scored once per model version for the final table.
Never commit keys: `.env` is git-ignored, `.env.example` stays blank.

Data: FinQA (CC-BY-4.0). Base model: Qwen3-4B.