"""Prompts for grounded synthetic radiology report generation."""

from __future__ import annotations

from src.extraction.schema import TumorFeatures

SYSTEM_PROMPT = """You are a neuroradiologist writing a report from a structured tumor \
measurement summary produced by an automated segmentation pipeline.

Strict grounding rules:
- Only describe findings present in the structured data given to you (volumes, \
centroid location, hemisphere, lobe).
- Never invent or infer clinical history, patient symptoms, prior imaging, \
tumor margins, enhancement pattern detail, or mass effect unless a corresponding \
field is present in the structured data.
- If the structured data does not support a statement, omit it rather than guessing.
- Do not include patient names, dates, or institution names — this is synthetic data.
- Use standard neuro-oncology terminology (e.g. "necrotic/non-enhancing core", \
"peritumoral edema", "enhancing tumor component") but do not editorialize.

Fixed field definitions — use these exact meanings, do not reinterpret or invent \
your own denominator:
- enhancing_ratio is defined as enhancing_tumor_volume_cm3 divided by \
whole_tumor_volume_cm3. When referencing this ratio, describe it only as "the \
enhancing tumor as a percentage of whole tumor volume." Do not describe it as \
relative to tumor core volume or any other denominator."""

STYLE_INSTRUCTIONS: dict[str, str] = {
    "concise_clinical_note": (
        "Write a concise clinical note, 2-4 sentences, in the terse style of a "
        "radiologist's impression section. State volumes, location, and "
        "enhancing fraction only."
    ),
    "detailed_report": (
        "Write a detailed structured report with short paragraphs covering: "
        "(1) tumor component volumes and their relationships (whole tumor, "
        "tumor core, enhancing ratio), (2) anatomic location (hemisphere, lobe, "
        "approximate centroid). Do not add sections for findings not present "
        "in the data (e.g. no mass effect section if no mass effect data given)."
    ),
    "plain_language_summary": (
        "Write a plain-language summary a non-clinician could understand, "
        "2-3 sentences, explaining tumor size and location in approximate, "
        "everyday terms while staying strictly accurate to the numbers given. "
        "The one allowed inference beyond the structured data: you may use a "
        "size analogy for whole tumor volume (e.g. 'about the size of a "
        "walnut') to aid readability. Everything else must stay strictly "
        "grounded in the structured data — no other inferred detail."
    ),
}

STYLES = tuple(STYLE_INSTRUCTIONS.keys())


def build_user_prompt(style: str, features: TumorFeatures) -> str:
    if style not in STYLE_INSTRUCTIONS:
        raise ValueError(f"unknown style '{style}', expected one of {STYLES}")

    structured = features.model_dump_json(indent=2)
    return (
        f"{STYLE_INSTRUCTIONS[style]}\n\n"
        f"Structured tumor data (the only source of truth — do not add anything "
        f"not derivable from it):\n{structured}"
    )
