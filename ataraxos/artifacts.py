"""Atomic checkpoint, JSON, and log operations."""
import json
import os
from pathlib import Path
import tempfile

import torch


def atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".", delete=False) as file:
        temp = Path(file.name)
        try:
            write(file)
            file.flush()
            os.fsync(file.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def write_json(path, data):
    atomic(path, lambda file: file.write(json.dumps(data, ensure_ascii=False, allow_nan=False,
                                                   separators=(",", ":")).encode()))


def save(path, payload):
    atomic(path, lambda file: torch.save(payload, file))


def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def rows(path):
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    result = []
    for i, line in enumerate(lines):
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
    return result


def align(path, update):
    if path.exists():
        selected = [row for row in rows(path) if row["update"] <= update]
        atomic(path, lambda file: file.writelines((json.dumps(row, ensure_ascii=False) + "\n").encode()
                                                for row in selected))
