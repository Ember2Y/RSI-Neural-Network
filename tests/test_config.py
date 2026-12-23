import json
import pytest
from common import Strategy, initial_strategy, validate_epochs, validate_budget, write_json, read_json

def test_initial():
    strategy = initial_strategy()
    assert Strategy.parse(strategy.to_json()) == strategy

@pytest.mark.parametrize("key,value", [("learning_rate",0.),("learning_rate",float("nan")),
    ("hidden_dim",64),("hidden_dim",True),("dropout",.6),("weight_decay",-.1),
    ("batch_size",1024),("optimizer","exec"),("optimizer",[])])
def test_invalid_config(key,value):
    config = initial_strategy().to_dict()
    config[key] = value
    with pytest.raises((ValueError,TypeError)):
        Strategy.parse(config)

def test_no_code_or_additional_fields():
    with pytest.raises(ValueError):
        Strategy.parse("__import__('os').system('echo dangerous')")
    config = initial_strategy().to_dict()
    config["epochs"] = 1000
    with pytest.raises(ValueError):
        Strategy.parse(config)

def test_duplicate_json_keys():
    text = initial_strategy().to_json().replace('"dropout": 0.2', '"dropout": 0.2, "dropout": 0.3')
    with pytest.raises(ValueError):
        Strategy.parse(text)

@pytest.mark.parametrize("epochs", [0,11,True])
def test_epoch_limits(epochs):
    with pytest.raises(ValueError):
        validate_epochs(epochs)

@pytest.mark.parametrize("budget", [1,13,True])
def test_budget_limits(budget):
    with pytest.raises(ValueError):
        validate_budget(budget)

def test_json_roundtrip(tmp_path):
    target = tmp_path/"folder with spaces"/"metrics.json"
    write_json(target,{"seed":42,"accuracy":.5})
    assert read_json(target)["seed"] == 42


def test_missing_fields_rejected():
    with pytest.raises(ValueError):
        Strategy.parse({})

def test_infinity_rejected():
    with pytest.raises(ValueError):
        Strategy.parse(initial_strategy().to_json().replace('0.001','Infinity',1))
