"""Append observations as they finish. Identical graphs share one object."""

import gzip
import hashlib
import json
from pathlib import Path


def encode(value):
    return json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def store(root, kind, value):
    return store_bytes(root, kind, encode(value))


def store_bytes(root, kind, raw):
    key = hashlib.sha256(raw).hexdigest()
    path = Path(root) / kind / (key + ".json.gz")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(gzip.compress(raw, mtime=0))
    return key


def read(root, kind, key):
    return json.loads(read_bytes(root, kind, key))


def read_bytes(root, kind, key):
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("invalid object id")
    raw = gzip.decompress((Path(root) / kind / (key + ".json.gz")).read_bytes())
    if hashlib.sha256(raw).hexdigest() != key:
        raise ValueError("object digest mismatch")
    return raw


def append(root, record):
    with (root / "evaluations.jsonl").open("ab") as f:
        f.write(encode(record) + b"\n")


def destination(stem):
    base = Path("runs/learning") / stem
    path = base
    number = 1
    while path.exists():
        number += 1
        path = base.with_name(f"{stem}-{number}")
    return path
