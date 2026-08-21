"""Pydantic schema for structured tumor features extracted from a segmentation mask."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Hemisphere = Literal["left", "right"]
Lobe = Literal["frontal", "parietal", "temporal", "occipital", "unknown"]


class TumorFeatures(BaseModel):
    patient_id: str

    necrotic_core_volume_cm3: float = Field(ge=0)
    edema_volume_cm3: float = Field(ge=0)
    enhancing_tumor_volume_cm3: float = Field(ge=0)
    whole_tumor_volume_cm3: float = Field(ge=0)
    tumor_core_volume_cm3: float = Field(ge=0)
    enhancing_ratio: float = Field(ge=0, le=1)

    centroid_voxel: tuple[float, float, float]
    hemisphere: Hemisphere
    lobe: Lobe
