from finllm.sft_train import IGNORE, encode, pad_batch


class FakeTok:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and enable_thinking is False
        return "".join(m["content"] for m in messages) + "<A>"

    def __call__(self, text, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": [ord(c) for c in text]}


MSGS = [{"role": "system", "content": "S"}, {"role": "user", "content": "UU"},
        {"role": "assistant", "content": "ans"}]


def test_prompt_masked_answer_trained():
    out = encode(FakeTok(), MSGS)
    n_prompt = len("SUU<A>")
    assert out["labels"][:n_prompt] == [IGNORE] * n_prompt
    assert out["labels"][n_prompt:] == out["input_ids"][n_prompt:]
    assert len(out["input_ids"]) == len(out["labels"])


def test_answer_ends_with_end_token():
    out = encode(FakeTok(), MSGS)
    assert "".join(chr(i) for i in out["input_ids"]).endswith("ans<|im_end|>")


def test_too_long_dropped():
    assert encode(FakeTok(), MSGS, max_len=5) is None


def test_pad_batch_masks_padding():
    b = pad_batch([{"input_ids": [1, 2, 3], "labels": [IGNORE, 2, 3]},
                   {"input_ids": [4], "labels": [4]}], pad_id=0)
    assert b["input_ids"] == [[1, 2, 3], [4, 0, 0]]
    assert b["labels"][1] == [4, IGNORE, IGNORE]
    assert b["attention_mask"] == [[1, 1, 1], [1, 0, 0]]
