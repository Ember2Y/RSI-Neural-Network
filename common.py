"""Project paths, strict configuration validation and durable JSON records."""
from __future__ import annotations
import hashlib
import json
import math
import os
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MAX_EPOCHS = 10
MAX_EVALUATIONS = 12
PARAMETERS = {"learning_rate", "hidden_dim", "dropout", "weight_decay", "batch_size", "optimizer"}

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def new_run(prefix):
    path = ROOT / "results" / "logs" / (prefix + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    path.mkdir(parents=True, exist_ok=False)
    return path

def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result

@dataclass(frozen=True)
class Strategy:
    learning_rate: float
    hidden_dim: int
    dropout: float
    weight_decay: float
    batch_size: int
    optimizer: str

    @classmethod
    def parse(cls, value):
        if isinstance(value, str):
            if len(value) > 16384:
                raise ValueError("Candidate JSON exceeds 16 KiB")
            value = json.loads(value, object_pairs_hook=_unique_object,
                               parse_constant=lambda text: (_ for _ in ()).throw(ValueError(f"Nonfinite number: {text}")))
        if not isinstance(value, dict) or set(value) != PARAMETERS:
            raise ValueError("Candidate must contain exactly the six allowed strategy fields")
        for key, low, high in (("learning_rate", 0.0001, 0.01), ("dropout", 0., 0.5), ("weight_decay", 0., 0.001)):
            number = value[key]
            if type(number) not in (int, float) or not math.isfinite(number) or not low <= number <= high:
                raise ValueError(f"{key} must be a finite number in [{low}, {high}]")
        for key, choices in (("hidden_dim", (128, 256, 512)), ("batch_size", (64, 128, 256))):
            if type(value[key]) is not int or value[key] not in choices:
                raise ValueError(f"{key} must be one of {choices}")
        if type(value["optimizer"]) is not str or value["optimizer"] not in ("Adam", "SGD"):
            raise ValueError("optimizer must be Adam or SGD")
        return cls(**value)

    def to_dict(self):
        return asdict(self)

    def to_json(self):
        return json.dumps(self.to_dict(), sort_keys=True)

    def fingerprint(self):
        return hashlib.sha256(self.to_json().encode()).hexdigest()

def initial_strategy():
    return Strategy.parse(read_json(ROOT / "configs" / "initial_config.json"))

def validate_epochs(epochs):
    if type(epochs) is not int or not 1 <= epochs <= MAX_EPOCHS:
        raise ValueError(f"epochs must be an integer from 1 to {MAX_EPOCHS}")

def validate_budget(budget):
    if type(budget) is not int or not 2 <= budget <= MAX_EVALUATIONS:
        raise ValueError(f"budget must be an integer from 2 to {MAX_EVALUATIONS}")

def changes(parent, candidate):
    return {k: {"before": parent[k], "after": candidate[k]} for k in sorted(PARAMETERS) if parent[k] != candidate[k]}


def source_fingerprints():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in ("common.py", "model.py", "data.py", "evaluator.py", "feedback.py")}
