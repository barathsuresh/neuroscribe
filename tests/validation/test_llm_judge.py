from unittest.mock import AsyncMock, MagicMock

import pytest

from src.validation.llm_judge import JudgeResult, _parse_judge_response, judge_report
from src.validation.numeric_check import check_numeric_grounding

STRUCTURED = {
    "necrotic_core_volume_cm3": 3.624,
    "edema_volume_cm3": 7.553,
    "enhancing_tumor_volume_cm3": 10.786,
    "whole_tumor_volume_cm3": 21.963,
    "tumor_core_volume_cm3": 14.41,
    "enhancing_ratio": 0.4910986659381687,
    "centroid_voxel": [150.895, 171.378, 101.566],
    "hemisphere": "right",
    "lobe": "frontal",
}

# The exact bug caught during the 5-patient test run: the number (0.49) is
# correct, but the denominator described in prose is wrong (tumor core
# instead of whole tumor).
BUGGY_TEXT = (
    "The whole tumor volume measures 21.963 cm³, comprising a tumor core "
    "volume of 14.410 cm³ and peritumoral edema volume of 7.553 cm³. The "
    "tumor core consists of a necrotic/non-enhancing core of 3.624 cm³ and "
    "an enhancing tumor component of 10.786 cm³. The enhancing ratio "
    "(enhancing tumor volume relative to tumor core volume) is 0.49, "
    "indicating that approximately 49% of the tumor core demonstrates "
    "enhancement."
)


def _mock_client(response_text: str) -> MagicMock:
    client = MagicMock()
    completion = MagicMock()
    completion.choices = [MagicMock(message=MagicMock(content=response_text))]
    client.chat.completions.create = AsyncMock(return_value=completion)
    return client


def test_numeric_check_passes_the_buggy_report():
    """The original bug's number is correct and traceable — numeric_check
    alone cannot catch a wrong-denominator description."""
    result = check_numeric_grounding(BUGGY_TEXT, STRUCTURED)
    assert result.passed is True


@pytest.mark.asyncio
async def test_llm_judge_catches_wrong_denominator_description():
    judge_verdict = (
        '{"passed": false, "issues": ["States enhancing ratio is relative to '
        'tumor core volume, but 10.786 / 21.963 = 0.491 is enhancing tumor '
        'relative to WHOLE tumor volume, not tumor core (14.410)."]}'
    )
    client = _mock_client(judge_verdict)

    result = await judge_report(client, BUGGY_TEXT, STRUCTURED)

    assert result.passed is False
    assert len(result.issues) == 1
    assert "whole" in result.issues[0].lower() or "tumor core" in result.issues[0].lower()


def test_parse_judge_response_handles_code_fence():
    fenced = '```json\n{"passed": true, "issues": []}\n```'
    result = _parse_judge_response(fenced)
    assert result == JudgeResult(passed=True, issues=[])


def test_parse_judge_response_fails_closed_on_garbage():
    result = _parse_judge_response("not json at all")
    assert result.passed is False
    assert result.issues
