"""Layer 1 grounding check: every number in generated text must trace back
to a value present in the structured input, within tolerance.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.validation.size_analogy_allowlist import strip_size_analogies

# Some models (e.g. an untuned base model, observed empirically comparing
# base vs finetuned output) format units in LaTeX: "$135.9 \\text{ cm}^3$".
# The "^3" here is typographic notation for "cubic", not a claimed
# measurement -- left unstripped, it gets extracted as a bare unsupported
# number "3" on nearly every volume mention, wildly inflating the apparent
# hallucination rate with a false positive rather than a real one. Strip
# \\text{...} wrappers (keeping their contents, since real numbers can be
# inside), then drop caret-exponent notation and stray math-mode $ delimiters
# entirely, before the number regex ever runs.
_LATEX_TEXT_WRAPPER_RE = re.compile(r"\\text\{([^}]*)\}")
_LATEX_EXPONENT_RE = re.compile(r"\^\d+")


def _strip_latex_markup(text: str) -> str:
    text = _LATEX_TEXT_WRAPPER_RE.sub(r"\1", text)
    text = _LATEX_EXPONENT_RE.sub("", text)
    text = text.replace("$", " ")
    return text


# Regular NBSP (U+00A0) and narrow NBSP (U+202F) both show up in generated
# text before "%" (e.g. "13.1 %"). Normalize to a plain space before
# number extraction. Written as explicit escapes to avoid any ambiguity
# with visually-identical regular spaces.
_NBSP_CHARS = (" ", " ")

# Word-boundary the match so digits glued to letters/underscores/other digits
# (e.g. "20" and "41" inside "BraTS20_Training_041") aren't mistaken for
# standalone numeric claims. The lookbehind alone fully blocks this: for
# "_041", every candidate start position ("0" preceded by "_", "4" preceded
# by "0", "1" preceded by "4") is excluded by the letter/digit/underscore
# lookbehind — no lookahead is needed for that case. The lookahead only
# excludes a following digit/underscore (still part of the same run/token),
# not a following letter — a trailing letter is normal for a glued unit
# ("5mm", "3cm"), which must still be extracted as a real number, not
# swallowed the same way a glued identifier suffix would be.
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?![0-9_])")

VOLUME_FIELDS = (
    "necrotic_core_volume_cm3",
    "edema_volume_cm3",
    "enhancing_tumor_volume_cm3",
    "whole_tumor_volume_cm3",
    "tumor_core_volume_cm3",
)
VOLUME_ABS_TOLERANCE_CM3 = 0.5
VOLUME_REL_TOLERANCE = 0.01  # 1% — covers coarse rounding on larger volumes
RATIO_TOLERANCE = 0.01
PERCENTAGE_TOLERANCE = 1.0
CENTROID_TOLERANCE = 1.0


def _volume_tolerance(value: float) -> float:
    return max(VOLUME_ABS_TOLERANCE_CM3, VOLUME_REL_TOLERANCE * abs(value))


@dataclass
class NumericCheckResult:
    passed: bool
    unsupported_numbers: list[float] = field(default_factory=list)


def _normalize_whitespace(text: str) -> str:
    for ch in _NBSP_CHARS:
        text = text.replace(ch, " ")
    return text


def extract_numbers(text: str) -> list[float]:
    """Pull every decimal/integer literal out of text, ignoring allowlisted
    size-analogy phrases, LaTeX unit-exponent notation, and normalizing
    unicode whitespace variants.
    """
    text = _strip_latex_markup(text)
    text = _normalize_whitespace(text)
    text = strip_size_analogies(text)
    return [float(m) for m in _NUMBER_RE.findall(text)]


def _traceable_values(structured: dict[str, Any]) -> list[tuple[float, float]]:
    """Return (value, tolerance) pairs derivable from the structured input."""
    values: list[tuple[float, float]] = []

    for field_name in VOLUME_FIELDS:
        value = structured.get(field_name)
        if value is not None:
            value = float(value)
            values.append((value, _volume_tolerance(value)))

    ratio = structured.get("enhancing_ratio")
    if ratio is not None:
        ratio = float(ratio)
        values.append((ratio, RATIO_TOLERANCE))
        values.append((ratio * 100, PERCENTAGE_TOLERANCE))

    for coord in structured.get("centroid_voxel") or []:
        values.append((float(coord), CENTROID_TOLERANCE))

    return values


def is_traceable(number: float, structured: dict[str, Any]) -> bool:
    return any(abs(number - value) <= tol for value, tol in _traceable_values(structured))


def check_numeric_grounding(generated_text: str, structured_input: dict[str, Any]) -> NumericCheckResult:
    """Flag any number in generated_text that isn't traceable, within tolerance,
    to a field in structured_input.
    """
    numbers = extract_numbers(generated_text)
    unsupported = [n for n in numbers if not is_traceable(n, structured_input)]
    return NumericCheckResult(passed=len(unsupported) == 0, unsupported_numbers=unsupported)
