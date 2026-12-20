import pytest


@pytest.fixture
def raw_item():
    return {
        "id": "ABC/2009/page_1.pdf-1",
        "pre_text": ["net sales were $ 5829 million in 2009 ."],
        "post_text": ["amounts are in millions ."],
        "table": [["", "2009", "2008"], ["net sales", "5829", "5735"]],
        "qa": {
            "question": "what was the percent change in net sales from 2008 to 2009?",
            "answer": "1.6%",
            "exe_ans": 0.01639,
            "program": "subtract(5829, 5735), divide(#0, 5735)",
            "program_re": "divide(subtract(5829, 5735), 5735)",
        },
    }