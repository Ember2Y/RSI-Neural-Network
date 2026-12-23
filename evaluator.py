"""Real training, validation and auditable candidate records."""
from __future__ import annotations
import gc
import json
import threading
import time
from pathlib import Path
from filelock import FileLock
import torch
from torch import nn
from torch.utils.data import DataLoader
from common import ROOT, Strategy, changes, utc_now, validate_epochs, write_json
from model import MLP, seed_everything, select_device
from feedback import build_feedback

TRAINING_LOCK = threading.Lock()
_DEFAULT_PARENT = object()

def measure(model, loader, device):
    model.eval()
    loss_sum, correct, count = 0., 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss_sum += nn.functional.cross_entropy(logits, y, reduction="sum").item()
            correct += (logits.argmax(1) == y).sum().item()
            count += len(y)
    if count == 0:
        raise ValueError("Evaluation dataset is empty")
    return correct / count, loss_sum / count

def train_and_evaluate(config, train, validation, epochs=2, seed=42, checkpoint=None):
    validate_epochs(epochs)
    config = Strategy.parse(config) if not isinstance(config, Strategy) else config
    with TRAINING_LOCK, FileLock(ROOT / "results" / ".training.lock", timeout=600):
        seed_everything(seed)
        device = select_device()
        model = MLP(config).to(device)
        optimizer = (torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
                     if config.optimizer == "Adam" else
                     torch.optim.SGD(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay))
        generator = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(train, batch_size=config.batch_size, shuffle=True, generator=generator, num_workers=0)
        val_loader = DataLoader(validation, batch_size=256, shuffle=False, num_workers=0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        history = []
        try:
            for epoch in range(epochs):
                model.train()
                total, correct, count = 0., 0, 0
                for x, y in train_loader:
                    x, y = x.to(device), y.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(x)
                    loss = nn.functional.cross_entropy(logits, y)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite training loss")
                    loss.backward()
                    optimizer.step()
                    total += loss.item() * len(y)
                    correct += (logits.argmax(1) == y).sum().item()
                    count += len(y)
                if count == 0:
                    raise ValueError("Training dataset is empty")
                # Validation is measured once after training so the final test partition is not inspected per epoch.
                history.append({"epoch": epoch + 1, "train_loss": total / count, "train_accuracy": correct / count})
            accuracy, val_loss = measure(model, val_loader, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            if checkpoint:
                checkpoint = Path(checkpoint)
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": model.cpu().state_dict(), "candidate": config.to_dict(),
                            "seed": seed, "epochs": epochs}, checkpoint)
            return {"validation_accuracy": accuracy, "validation_loss": val_loss, "training_time": elapsed,
                    "training_history": history, "device": str(device), "epochs": epochs, "seed": seed, "error": None}
        finally:
            del model, optimizer, train_loader, val_loader
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

class Evaluator:
    def __init__(self, bundle, run_dir, epochs=2, seed=42, budget=12, detailed=True):
        validate_epochs(epochs)
        if type(budget) is not int or not 1 <= budget <= 12:
            raise ValueError("Evaluation budget must be 1..12")
        self.bundle, self.run_dir = bundle, Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.epochs, self.seed, self.budget, self.detailed = epochs, seed, budget, detailed
        self.records, self.attempts, self.training_evaluations = [], 0, 0
        self.best_record = None

    def evaluate(self, candidate, parent=_DEFAULT_PARENT, reflection_feedback=None):
        self.attempts += 1
        version = f"V{self.attempts - 1}"
        parent = self.best_record if parent is _DEFAULT_PARENT else parent
        record = {"iteration": self.attempts, "new_version": version,
                  "parent_version": parent["new_version"] if parent else None,
                  "seed": self.seed, "timestamp_utc": utc_now(), "split_id": self.bundle.split_id,
                  "candidate": None, "validation_accuracy": None, "validation_loss": None,
                  "training_time": 0., "training_history": [], "accepted": False, "is_historical_best": False,
                  "parameter_changes": {}, "reflection_feedback": reflection_feedback,
                  "trained": False, "error": None}
        try:
            strategy = Strategy.parse(candidate)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            record["error"] = str(exc)
        else:
            record["candidate"] = strategy.to_dict()
            if parent and parent.get("candidate"):
                record["parameter_changes"] = changes(parent["candidate"], record["candidate"])
            if self.training_evaluations >= self.budget:
                raise RuntimeError("Real neural-network evaluation budget exhausted")
            self.training_evaluations += 1
            record["training_evaluation"] = self.training_evaluations
            try:
                record.update(train_and_evaluate(strategy, self.bundle.train, self.bundle.validation, self.epochs, self.seed))
                record["trained"] = True
            except RuntimeError as exc:
                record["error"] = "CUDA out of memory" if "out of memory" in str(exc).lower() else "PyTorch training failed"
            if record["trained"]:
                is_best = self.best_record is None or record["validation_accuracy"] > self.best_record["validation_accuracy"]
                record["accepted"] = record["is_historical_best"] = is_best
                if is_best:
                    self.best_record = record
        record["feedback"] = build_feedback(record, self.detailed)
        record["score"] = record["validation_accuracy"] if record["trained"] else 0.
        self.records.append(record)
        write_json(self.run_dir / f"candidate_{self.attempts:03d}.json", record)
        write_json(self.run_dir / "evaluations.json", self.records)
        if self.best_record:
            write_json(self.run_dir / "best_config.json", self.best_record["candidate"])
        return record["score"], record["feedback"]

    def __call__(self, candidate):
        return self.evaluate(candidate)
