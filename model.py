"""Fixed MLP. Candidates may only choose validated hyperparameters."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import random
import numpy as np
import torch
from torch import nn
from common import Strategy

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(min(4, os.cpu_count() or 1))

def select_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MLP(nn.Sequential):
    def __init__(self, config):
        config = Strategy.parse(config) if not isinstance(config, Strategy) else config
        super().__init__(nn.Flatten(), nn.Linear(784, config.hidden_dim), nn.ReLU(),
                         nn.Dropout(config.dropout), nn.Linear(config.hidden_dim, 10))
