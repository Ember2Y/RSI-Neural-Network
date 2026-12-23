import torch
from common import initial_strategy, read_json
from experiments.formal_core import BASE, search_bundle

def test_formal_split_is_stratified_and_disjoint():
    train,val,split=search_bundle()
    m=read_json(BASE/"summary/split.json")
    assert len(train)==48000 and len(val)==12000
    assert not set(m["train_indices"]) & set(m["validation_indices"])
    assert len(set(m["train_indices"]+m["validation_indices"]))==60000
    assert all(x["train"]==4800 and x["validation"]==1200 for x in m["class_counts"].values())
    assert split==m["split_id"]

def test_formal_initial_batch_is_128():
    assert initial_strategy().batch_size==128

def test_data_remains_cpu():
    train,val,_=search_bundle()
    assert train.tensors[0].device.type=="cpu"
    assert val.tensors[0].device.type=="cpu"
