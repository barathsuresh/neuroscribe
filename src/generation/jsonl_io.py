"""Shared JSONL read/append helpers for checkpointed generation runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def load_checkpoint_keys(path: Path, key_fields: Iterable[str]) -> set[tuple]:
    """Return the set of key_fields tuples already present in an existing JSONL."""
    key_fields = tuple(key_fields)
    return {tuple(row[k] for k in key_fields) for row in read_jsonl(path)}
