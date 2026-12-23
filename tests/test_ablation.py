import pytest
from common import initial_strategy
from experiments.ablation import extract_json, random_strategy
import random

def test_fenced_json_parsing():
    strategy=initial_strategy()
    assert extract_json("```json\n"+strategy.to_json()+"\n```")==strategy.to_dict()

def test_generated_code_rejected():
    with pytest.raises(ValueError):
        extract_json("```python\nprint('no')\n```")

def test_random_strategy_valid_and_deterministic():
    from common import Strategy
    a,b=random.Random(42),random.Random(42)
    for _ in range(10):
        left,right=random_strategy(a),random_strategy(b)
        assert left==right
        assert Strategy.parse(left)
