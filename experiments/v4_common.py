"""Frozen protocol, data access and run integrity for V4."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import torch

from common import ROOT, Strategy, read_json, write_json
from data import VerifiedFashionMNIST, tensors

BASE = ROOT / "results" / "formal_v4"
PROTOCOL_FILE = BASE / "protocol.json"
PROTOCOL = read_json(PROTOCOL_FILE)
RUNTIME_FILES = ("v4_common.py", "v4_training.py", "run_v4.py", "v4_search.py", "v4_api.py", "v4_preflight.py")


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def obj_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def canonical(value):
    result = Strategy.parse(value).to_dict()
    for key in ("learning_rate", "dropout", "weight_decay"):
        result[key] = float(result[key]) + 0.0
    return result


def guard_output(path):
    path = Path(path).resolve()
    if not path.is_relative_to(BASE.resolve()) or path == BASE.resolve():
        raise RuntimeError("Output outside V4 results")
    return path


def freeze(path, value):
    path = guard_output(path)
    if path.exists():
        if read_json(path) != value:
            raise RuntimeError(f"Frozen record drift at {path}")
    else:
        if PROTOCOL_FILE == path:
            raise RuntimeError("Run cannot replace Phase 0 protocol")
        write_json(path, value)
    return value


def verify_historical():
    for rel, expected in read_json(ROOT / "results/course_final/audit.json")["historical_json_sha256"].items():
        if file_hash(ROOT / rel) != expected:
            raise RuntimeError(f"Historical result drift: {rel}")


def verify_static():
    audit = read_json(BASE / "phase0_audit.json")
    if file_hash(PROTOCOL_FILE) != audit["protocol_sha256"]:
        raise RuntimeError("Approved protocol SHA-256 mismatch")
    sw = PROTOCOL["software"]
    for path, expected in {**sw["project_source_sha256_at_audit"],
                           **audit["historical_read_only_audit"]["key_input_sha256"],
                           **PROTOCOL["data"]["train_raw_sha256"]}.items():
        if file_hash(ROOT / path) != expected:
            raise RuntimeError(f"Source or data drift: {path}")
    for path, expected in sw["gepa_package_source_sha256"].items():
        actual = Path(importlib.metadata.distribution("gepa").locate_file(f"gepa/{path}"))
        if file_hash(actual) != expected:
            raise RuntimeError(f"Official GEPA source drift: {path}")
    versions = {name: importlib.metadata.version(name) for name in sw["packages"]}
    if versions != sw["packages"] or sys.version.split()[0] != sw["python"]:
        raise RuntimeError("Runtime package version drift")
    gpu = torch.cuda.get_device_properties(0)
    if gpu.name != PROTOCOL["training"]["gpu"] or not 3.8*2**30 <= gpu.total_memory <= 4*2**30:
        raise RuntimeError("Expected RTX 3050 Laptop 4GB")
    return {"protocol_sha256": audit["protocol_sha256"], "python": sys.version.split()[0],
            "versions": versions, "gpu": gpu.name, "gpu_total_bytes": gpu.total_memory}


def runtime_freeze():
    static = verify_static()
    trainer = Path(__file__).parent
    runtime = {**static, "v4_code": {name:file_hash(trainer/name) for name in RUNTIME_FILES}}
    return freeze(BASE/"runtime.json", runtime)


def training_job(scope, partition, runtime):
    return {"scope":scope, "dataset":partition,
            "search_split_id":PROTOCOL["data"]["split_id"] if partition=="search" else None,
            "protocol_sha256":runtime["protocol_sha256"],
            "trainer_sha256":runtime["v4_code"]["v4_training.py"],
            "runtime_sha256":obj_hash(runtime)}


def search_bundle():
    split = read_json(ROOT / PROTOCOL["data"]["manifest_path"])
    tr, va = split["train_indices"], split["validation_indices"]
    if (len(tr), len(va)) != (48000, 12000) or set(tr+va) != set(range(60000)):
        raise RuntimeError("Search split membership mismatch")
    actual = hashlib.sha256(torch.tensor(tr+va, dtype=torch.int64).numpy().tobytes()).hexdigest()
    if actual != PROTOCOL["data"]["split_id"]:
        raise RuntimeError("Search split ID mismatch")
    ds = VerifiedFashionMNIST(ROOT/"data", train=True, download=False)
    return tensors(ds, torch.tensor(tr)), tensors(ds, torch.tensor(va))


def final_bundle(frozen_hash, runtime):
    path=BASE/"final/frozen_plan.json"
    if not path.is_file() or file_hash(path)!=frozen_hash:
        raise PermissionError("Frozen final plan is required before test data access")
    manifest=read_json(path)
    if manifest["protocol_sha256"]!=runtime["protocol_sha256"] or manifest["runtime_sha256"]!=obj_hash(runtime):
        raise RuntimeError("Final plan provenance mismatch")
    digest=read_json(ROOT/"results/formal_v2/summary/dataset_integrity.json")
    import gzip
    raw=ROOT/"data/VerifiedFashionMNIST/raw"
    seen=set()
    for record in digest["checks"]:
        if not record["file"].startswith("t10k-"):
            continue
        seen.add(record["file"])
        p=raw/record["file"]
        if hashlib.md5(p.read_bytes()).hexdigest()!=record["expected_md5"]:
            raise RuntimeError("Official test archive integrity failure")
        if (raw/p.stem).read_bytes()!=gzip.decompress(p.read_bytes()):
            raise RuntimeError("Official test raw file does not match archive")
    if seen!={"t10k-images-idx3-ubyte.gz","t10k-labels-idx1-ubyte.gz"}:
        raise RuntimeError("Official test archive integrity manifest is incomplete")
    x=VerifiedFashionMNIST(ROOT/"data",train=True,download=False)
    y=VerifiedFashionMNIST(ROOT/"data",train=False,download=False)
    if len(x)!=60000 or len(y)!=10000:
        raise RuntimeError("Official sample count mismatch")
    return tensors(x),tensors(y)

