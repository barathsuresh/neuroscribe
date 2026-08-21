"""Request/response models for the serving API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.extraction.schema import TumorFeatures
from src.generation.prompts import STYLES

Style = str  # validated against STYLES at request time (see app.py) — kept as
# str here rather than Literal[*STYLES] so this module doesn't need to be
# regenerated if STYLE_INSTRUCTIONS ever gains a new style.


class SegmentResponse(BaseModel):
    patient_id: str
    mask_summary: dict[str, int] = Field(description="voxel count per BraTS label (0/1/2/4)")
    mask_shape: tuple[int, int, int]
    mask_path: str
    processing_time_s: float


class ExtractResponse(BaseModel):
    features: TumorFeatures
    processing_time_s: float


class ReportRequest(BaseModel):
    features: TumorFeatures
    style: Style = "concise_clinical_note"


class ReportResponse(BaseModel):
    report_text: str
    style: Style
    processing_time_s: float


class QARequest(BaseModel):
    features: TumorFeatures
    question: str = Field(min_length=1)


class QAResponse(BaseModel):
    answer: str
    processing_time_s: float


class StageTimings(BaseModel):
    segmentation_s: float
    extraction_s: float
    generation_s: float
    total_s: float


class AnalyzeResponse(BaseModel):
    patient_id: str
    features: TumorFeatures
    style: Style
    report_text: str
    timings: StageTimings


class ErrorResponse(BaseModel):
    detail: str
