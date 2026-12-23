import json
import pytest
import torch
from torch.utils.data import TensorDataset
from common import initial_strategy
from data import DataBundle, load_search_data
from evaluator import Evaluator, train_and_evaluate

def tiny_bundle():
    # Synthetic unit-test fixtures only. Not scientific experiment evidence.
    generator=torch.Generator().manual_seed(123)
    x=torch.randn(32,1,28,28,generator=generator)
    y=torch.randint(0,10,(32,),generator=generator)
    ds=TensorDataset(x,y)
    return DataBundle(ds,ds,"synthetic-unit-fixture",list(range(32)),list(range(32)))

def test_invalid_candidate_never_trains(tmp_path):
    evaluator=Evaluator(tiny_bundle(),tmp_path,budget=1)
    score,feedback=evaluator("not JSON")
    assert score == 0 and "error" in feedback
    assert evaluator.training_evaluations == 0
    assert evaluator.records[0]["validation_accuracy"] is None

def test_real_pytorch_training_and_log(tmp_path):
    evaluator=Evaluator(tiny_bundle(),tmp_path,budget=1)
    score,feedback=evaluator(initial_strategy().to_json())
    assert 0 <= score <= 1
    assert len(feedback["training_history"]) == 2
    assert evaluator.training_evaluations == 1
    record=json.loads((tmp_path/"candidate_001.json").read_text(encoding="utf-8"))
    assert record["trained"] and record["training_time"] > 0
    assert record["parent_version"] is None
    with pytest.raises(RuntimeError,match="budget exhausted"):
        evaluator(initial_strategy().to_json())

def test_reproducible_training():
    ds=tiny_bundle().train
    first=train_and_evaluate(initial_strategy(),ds,ds,epochs=1)
    second=train_and_evaluate(initial_strategy(),ds,ds,epochs=1)
    assert first["validation_accuracy"] == second["validation_accuracy"]
    assert first["validation_loss"] == second["validation_loss"]
    assert first["training_history"] == second["training_history"]

def test_minimal_feedback_has_no_diagnostics(tmp_path):
    evaluator=Evaluator(tiny_bundle(),tmp_path,budget=1,detailed=False)
    _,feedback=evaluator(initial_strategy().to_json())
    assert set(feedback) == {"validation_accuracy","validation_loss"}

@pytest.mark.integration
def test_fashion_mnist_training_and_disjoint_split(tmp_path):
    bundle=load_search_data(256,128)
    assert not set(bundle.train_indices) & set(bundle.validation_indices)
    evaluator=Evaluator(bundle,tmp_path,budget=1)
    score,_=evaluator(initial_strategy().to_json())
    assert 0 <= score <= 1
    assert evaluator.records[0]["trained"]
