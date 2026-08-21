"""Pydantic schemas for synthetic generation outputs."""

from __future__ import annotations

from pydantic import BaseModel

from src.extraction.schema import TumorFeatures


class GeneratedReport(BaseModel):
    patient_id: str
    style: str
    structured_input: TumorFeatures
    generated_text: str


class QAPair(BaseModel):
    question: str
    answer: str


class GeneratedQA(BaseModel):
    patient_id: str
    structured_input: TumorFeatures
    qa_pairs: list[QAPair]
