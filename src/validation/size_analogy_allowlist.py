"""Known-safe size analogy phrases exempted from numeric grounding checks.

Plain-language reports are explicitly permitted one inference beyond the
structured data: a size analogy (e.g. "about the size of a walnut"). These
phrases are stripped before number extraction so they can never trigger a
false positive in numeric_check.py.
"""

from __future__ import annotations

import re

_SIZE_OBJECTS = (
    "lime",
    "walnut",
    "egg",
    "large egg",
    "baseball",
    "tennis ball",
    "golf ball",
    "plum",
    "small plum",
    "lemon",
    "grape",
    "cherry",
    "blueberry",
    "grapefruit",
    "orange",
    "kiwi",
    "apple",
    "pea",
    "marble",
    "coin",
    "quarter",
)

SIZE_ANALOGY_PATTERN = re.compile(
    r"(?:about |approximately |roughly )?the size of (?:a|an) (?:small |large |medium )?"
    r"(?:" + "|".join(re.escape(obj) for obj in _SIZE_OBJECTS) + r")",
    re.IGNORECASE,
)


def strip_size_analogies(text: str) -> str:
    """Remove known-safe size analogy phrases from text before number scanning."""
    return SIZE_ANALOGY_PATTERN.sub(" ", text)


def contains_size_analogy(text: str) -> bool:
    return bool(SIZE_ANALOGY_PATTERN.search(text))
