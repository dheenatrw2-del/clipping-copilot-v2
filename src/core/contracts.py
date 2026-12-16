"""Helpers for reading and writing validated Pydantic JSON contracts."""

from __future__ import annotations

from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

TModel = TypeVar("TModel", bound=BaseModel)


def save_contract(model: BaseModel, path: Path) -> Path:
    """Serialize a Pydantic contract model to formatted UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(model.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_contract(model_cls: type[TModel], path: Path) -> TModel:
    """Read and validate a Pydantic contract model from UTF-8 JSON."""
    return model_cls.model_validate_json(path.read_text(encoding="utf-8"))
