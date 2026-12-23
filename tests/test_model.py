import pytest
import torch
from common import initial_strategy
from model import MLP, seed_everything, select_device

def test_forward_shape():
    assert MLP(initial_strategy())(torch.zeros(4,1,28,28)).shape == (4,10)

def test_seed_repeatable():
    seed_everything(42)
    a=MLP(initial_strategy()).eval()(torch.ones(2,1,28,28))
    seed_everything(42)
    b=MLP(initial_strategy()).eval()(torch.ones(2,1,28,28))
    assert torch.equal(a,b)

def test_device_choice():
    assert select_device().type == ("cuda" if torch.cuda.is_available() else "cpu")

@pytest.mark.gpu
def test_cuda_forward():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable on this host")
    output = MLP(initial_strategy()).cuda()(torch.zeros(2,1,28,28,device="cuda"))
    assert output.is_cuda and output.shape == (2,10)
