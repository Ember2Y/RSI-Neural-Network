"""Search only reads the official training partition. Test access is separate."""
from dataclasses import dataclass
import hashlib
import torch
from torch.utils.data import TensorDataset
from torchvision.datasets import FashionMNIST
from common import ROOT, write_json

class VerifiedFashionMNIST(FashionMNIST):
    # Official project mirror. torchvision checks the upstream MD5 for all IDX files.
    mirrors = ["https://fashion-mnist.s3.eu-central-1.amazonaws.com/"]

@dataclass
class DataBundle:
    train: TensorDataset
    validation: TensorDataset
    split_id: str
    train_indices: list
    validation_indices: list

def tensors(dataset, indices=None):
    x, y = dataset.data, dataset.targets
    if indices is not None:
        x, y = x[indices], y[indices]
    return TensorDataset((x.unsqueeze(1).float() / 255. - 0.2860) / 0.3530, y.long())

def load_search_data(train_size=6000, validation_size=2000, split_seed=2026):
    if type(train_size) is not int or type(validation_size) is not int or train_size < 10 or validation_size < 10 or train_size + validation_size > 60000:
        raise ValueError("Search sizes must be positive, each >= 10, and sum <= 60000")
    dataset = VerifiedFashionMNIST(ROOT / "data", train=True, download=True)
    generator = torch.Generator().manual_seed(split_seed)
    permutation = torch.randperm(len(dataset), generator=generator)
    train_idx = permutation[:train_size]
    val_idx = permutation[train_size:train_size+validation_size]
    split_id = hashlib.sha256(permutation.numpy().tobytes() + f"{train_size}:{validation_size}".encode()).hexdigest()
    manifest = {"dataset": "Fashion-MNIST", "source_partition": "official_train", "split_seed": split_seed,
                "train_size": train_size, "validation_size": validation_size, "split_id": split_id,
                "train_indices": train_idx.tolist(), "validation_indices": val_idx.tolist()}
    write_json(ROOT / "results" / "metrics" / f"split_{split_id[:16]}.json", manifest)
    return DataBundle(tensors(dataset, train_idx), tensors(dataset, val_idx), split_id,
                      train_idx.tolist(), val_idx.tolist())

def load_final_data():
    train = VerifiedFashionMNIST(ROOT / "data", train=True, download=True)
    test = VerifiedFashionMNIST(ROOT / "data", train=False, download=True)
    return tensors(train), tensors(test)
