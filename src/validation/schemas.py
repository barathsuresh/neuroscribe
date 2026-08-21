"""Pydantic schemas for groundedness validation results."""

from __future__ import annotations

from pydantic import BaseModel


class GroundednessResult(BaseModel):
    case_id: str
    numeric_consistency_ok: bool
    hallucinated_findings: list[str] = []
    location_consistency_ok: bool
    score: float
    passed: bool
