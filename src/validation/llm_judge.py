"""Layer 2 grounding check: an LLM judge verifies claims (especially ratio/
percentage relationships) actually follow from the structured data, catching
subtle mislabeling that numeric_check's number-matching can't (the number is
correct but its stated relationship isn't).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

from openai import AsyncOpenAI

from src.generation.generate import _call_model

DEFAULT_JUDGE_MODEL = "nvidia/nemotron-3-nano-30b-a3b"


def get_judge_model() -> str:
    """Judge model is deliberately smaller/cheaper than the generation model,
    configurable via NVIDIA_JUDGE_MODEL in case the default id changes.
    """
    return os.getenv("NVIDIA_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)


JUDGE_SYSTEM_PROMPT = """You are auditing a synthetic radiology report for grounding \
errors before it enters a training set.

Does every clinical claim in this report trace back to the provided structured data? \
Pay special attention to any ratio or percentage claims — verify the stated \
relationship (e.g. "X% of whole tumor volume") matches what's mathematically true \
given the source numbers, using the denominator, not just the number. List any \
unsupported or mismatched claims.

Two things are NOT errors, do not flag them:
1. Rounding. A percentage or volume that differs from the exact computed value by a \
small amount (up to roughly 1 percentage point, or up to roughly 0.5 of the stated \
unit for a volume) is normal rounding, not a mismatch. Only flag a number if it is \
wrong by more than that, or if it uses the wrong relationship/denominator entirely.
2. Size analogies. The report is explicitly permitted to describe the whole tumor \
volume with an everyday size analogy (e.g. "about the size of a walnut/lime/egg/ \
plum/lemon/baseball"). This is a permitted qualitative elaboration, not a \
fabricated measurement — do not flag it as unsupported.

Respond with ONLY a JSON object of the form:
{"passed": true or false, "issues": ["issue 1", "issue 2", ...]}
"passed" must be false if there is any unsupported claim (beyond the two exceptions \
above) or any claim that states an incorrect relationship (e.g. wrong denominator \
for a ratio), even if the number itself is correct. "issues" should be empty if \
passed is true."""


QA_JUDGE_SYSTEM_PROMPT = """You are auditing a synthetic Q&A answer for grounding errors \
before it enters a training set.

Does this answer correctly and only use information present in the provided structured \
data? Pay attention to any ratio or percentage claims — verify the stated relationship \
(e.g. "X% of whole tumor volume") matches what's mathematically true given the source \
numbers, using the denominator, not just the number.

Two things are NOT errors, do not flag them:
1. Rounding. A percentage or volume that differs from the exact computed value by a \
small amount (up to roughly 1 percentage point, or up to roughly 0.5 of the stated \
unit for a volume) is normal rounding, not a mismatch.
2. Size analogies. The answer may describe the whole tumor volume with an everyday \
size analogy (e.g. "about the size of a walnut/lime/egg/plum/lemon/baseball"). This is \
a permitted qualitative elaboration, not a fabricated measurement — do not flag it.

Respond with ONLY a JSON object of the form:
{"passed": true or false, "issues": ["issue 1", "issue 2", ...]}
"passed" must be false if the answer contains any unsupported claim (beyond the two \
exceptions above) or states an incorrect relationship (e.g. wrong denominator for a \
ratio), even if the number itself is correct. "issues" should be empty if passed is \
true."""


@dataclass
class JudgeResult:
    passed: bool
    issues: list[str] = field(default_factory=list)


def _build_judge_prompt(generated_text: str, structured_input: dict[str, Any]) -> str:
    return (
        f"Structured tumor data (source of truth):\n{json.dumps(structured_input, indent=2)}\n\n"
        f"Report to audit:\n{generated_text}"
    )


def _build_qa_judge_prompt(question: str, answer: str, structured_input: dict[str, Any]) -> str:
    return (
        f"Structured tumor data (source of truth):\n{json.dumps(structured_input, indent=2)}\n\n"
        f"Question: {question}\n"
        f"Answer to audit: {answer}"
    )


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    return text.strip()


def _parse_judge_response(text: str) -> JudgeResult:
    try:
        data = json.loads(_strip_code_fence(text))
        return JudgeResult(passed=bool(data.get("passed")), issues=list(data.get("issues", [])))
    except (json.JSONDecodeError, AttributeError, TypeError):
        # fail closed: an unparsable verdict is treated as a failure, not a pass
        return JudgeResult(passed=False, issues=[f"could not parse judge response: {text[:200]}"])


async def judge_report(
    client: AsyncOpenAI, generated_text: str, structured_input: dict[str, Any]
) -> JudgeResult:
    prompt = _build_judge_prompt(generated_text, structured_input)
    response_text = await _call_model(
        client, JUDGE_SYSTEM_PROMPT, prompt, model=get_judge_model(), temperature=0.0
    )
    return _parse_judge_response(response_text)


async def judge_qa_answer(
    client: AsyncOpenAI, question: str, answer: str, structured_input: dict[str, Any]
) -> JudgeResult:
    prompt = _build_qa_judge_prompt(question, answer, structured_input)
    response_text = await _call_model(
        client, QA_JUDGE_SYSTEM_PROMPT, prompt, model=get_judge_model(), temperature=0.0
    )
    return _parse_judge_response(response_text)
