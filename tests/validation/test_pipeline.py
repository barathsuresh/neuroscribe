import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.validation.pipeline import (
    LLM_JUDGE_FAILED,
    NUMERIC_CHECK_FAILED,
    ROW_TYPE_QA,
    ROW_TYPE_REPORT,
    run_pipeline,
)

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


def _mock_client(response_text: str) -> MagicMock:
    client = MagicMock()
    completion = MagicMock()
    completion.choices = [MagicMock(message=MagicMock(content=response_text))]
    client.chat.completions.create = AsyncMock(return_value=completion)
    return client


@pytest.mark.asyncio
async def test_pipeline_routes_by_failure_layer(tmp_path):
    records = [
        {
            "patient_id": "P_NUMERIC_FAIL",
            "style": "concise_clinical_note",
            "structured_input": STRUCTURED,
            "generated_text": "Whole tumor volume 21.96 cm³ with a midline shift of 5 mm.",
            "row_type": ROW_TYPE_REPORT,
        },
        {
            "patient_id": "P_JUDGE_FAIL",
            "style": "detailed_report",
            "structured_input": STRUCTURED,
            "generated_text": (
                "Enhancing ratio (relative to tumor core volume) is 0.49, "
                "whole tumor volume 21.963 cm³, tumor core 14.41 cm³."
            ),
            "row_type": ROW_TYPE_REPORT,
        },
        {
            "patient_id": "P_PASS",
            "style": "plain_language_summary",
            "structured_input": STRUCTURED,
            "generated_text": "Whole tumor volume about 21.963 cm³, right frontal lobe.",
            "row_type": ROW_TYPE_REPORT,
        },
    ]

    # judge fails the record whose text mentions "tumor core volume" as the
    # ratio denominator, passes everything else
    judge_client = _mock_client('{"passed": false, "issues": ["wrong denominator"]}')

    passed_path = tmp_path / "passed.jsonl"
    failed_path = tmp_path / "failed.jsonl"

    summary = await run_pipeline(
        records,
        passed_path=passed_path,
        failed_path=failed_path,
        client=judge_client,
        concurrency=3,
    )

    assert summary["total"] == 3
    # P_NUMERIC_FAIL never reaches the judge (numeric_check fails first)
    assert summary["failed"][NUMERIC_CHECK_FAILED] == 1
    # both P_JUDGE_FAIL and P_PASS reach the judge, which always fails here
    assert summary["failed"][LLM_JUDGE_FAILED] == 2
    assert summary["passed"] == 0

    assert passed_path.read_text() == ""
    failed_lines = failed_path.read_text().splitlines()
    assert len(failed_lines) == 3


@pytest.mark.asyncio
async def test_qa_row_with_fabricated_answer_number_is_flagged(tmp_path):
    """A QA answer with a fabricated number should be caught the same way a
    report would be — numeric_check runs on the answer text, not the question.
    """
    records = [
        {
            "patient_id": "P_QA_FABRICATED",
            "structured_input": STRUCTURED,
            "qa_index": 0,
            "question": "What is the enhancing tumor volume?",
            "answer": "The enhancing tumor volume is 10.786 cm³, with a midline shift of 5 mm.",
            "row_type": ROW_TYPE_QA,
        },
        {
            "patient_id": "P_QA_GROUNDED",
            "structured_input": STRUCTURED,
            "qa_index": 0,
            "question": "What is the enhancing tumor volume?",
            "answer": "The enhancing tumor volume is 10.786 cm³.",
            "row_type": ROW_TYPE_QA,
        },
    ]

    # judge is never reached for the fabricated one (numeric_check fails first);
    # judge passes the grounded one
    judge_client = _mock_client('{"passed": true, "issues": []}')

    passed_path = tmp_path / "passed.jsonl"
    failed_path = tmp_path / "failed.jsonl"

    summary = await run_pipeline(
        records, passed_path=passed_path, failed_path=failed_path, client=judge_client, concurrency=2
    )

    assert summary["total"] == 2
    assert summary["failed"][NUMERIC_CHECK_FAILED] == 1
    assert summary["passed"] == 1

    failed_rows = [json.loads(line) for line in failed_path.read_text().splitlines()]
    assert failed_rows[0]["patient_id"] == "P_QA_FABRICATED"
    assert failed_rows[0]["row_type"] == ROW_TYPE_QA
    assert "5.0" in failed_rows[0]["issue"] or "5" in failed_rows[0]["issue"]


@pytest.mark.asyncio
async def test_selective_row_type_run_preserves_other_type(tmp_path):
    """Re-running validation for row_type='qa' only must not wipe out
    previously-validated report rows already in the output files.
    """
    passed_path = tmp_path / "passed.jsonl"
    failed_path = tmp_path / "failed.jsonl"

    report_record = {
        "patient_id": "P_OLD_REPORT",
        "style": "concise_clinical_note",
        "structured_input": STRUCTURED,
        "generated_text": "Whole tumor volume about 21.963 cm³.",
        "row_type": ROW_TYPE_REPORT,
    }
    client = _mock_client('{"passed": true, "issues": []}')
    await run_pipeline([report_record], passed_path=passed_path, failed_path=failed_path, client=client)
    assert len(passed_path.read_text().splitlines()) == 1

    qa_record = {
        "patient_id": "P_NEW_QA",
        "structured_input": STRUCTURED,
        "qa_index": 0,
        "question": "What is the whole tumor volume?",
        "answer": "The whole tumor volume is 21.963 cm³.",
        "row_type": ROW_TYPE_QA,
    }
    await run_pipeline(
        [qa_record],
        passed_path=passed_path,
        failed_path=failed_path,
        client=client,
        row_types=(ROW_TYPE_QA,),
    )

    passed_rows = [json.loads(line) for line in passed_path.read_text().splitlines()]
    assert len(passed_rows) == 2
    ids = {r["patient_id"] for r in passed_rows}
    assert ids == {"P_OLD_REPORT", "P_NEW_QA"}


@pytest.mark.asyncio
async def test_rerun_resumes_instead_of_reprocessing_from_scratch(tmp_path):
    """Simulates a crash mid-run: the second call should skip records already
    validated by the first, not redo them (and not double-call the client).
    """
    records = [
        {
            "patient_id": f"P{i}",
            "style": "concise_clinical_note",
            "structured_input": STRUCTURED,
            "generated_text": "Whole tumor volume about 21.963 cm³.",
            "row_type": ROW_TYPE_REPORT,
        }
        for i in range(5)
    ]

    passed_path = tmp_path / "passed.jsonl"
    failed_path = tmp_path / "failed.jsonl"
    client = _mock_client('{"passed": true, "issues": []}')

    first_summary = await run_pipeline(records, passed_path=passed_path, failed_path=failed_path, client=client)
    assert first_summary["passed"] == 5
    first_call_count = client.chat.completions.create.await_count

    # rerun with the identical record set — nothing new should be processed
    second_summary = await run_pipeline(records, passed_path=passed_path, failed_path=failed_path, client=client)

    assert second_summary["total"] == 5
    assert second_summary["skipped"] == 5
    assert second_summary["newly_processed"] == 0
    assert second_summary["passed"] == 5
    # no additional API calls were made for already-validated records
    assert client.chat.completions.create.await_count == first_call_count
    assert len(passed_path.read_text().splitlines()) == 5


@pytest.mark.asyncio
async def test_force_reprocesses_already_validated_records(tmp_path):
    records = [
        {
            "patient_id": "P0",
            "style": "concise_clinical_note",
            "structured_input": STRUCTURED,
            "generated_text": "Whole tumor volume about 21.963 cm³.",
            "row_type": ROW_TYPE_REPORT,
        }
    ]
    passed_path = tmp_path / "passed.jsonl"
    failed_path = tmp_path / "failed.jsonl"
    client = _mock_client('{"passed": true, "issues": []}')

    await run_pipeline(records, passed_path=passed_path, failed_path=failed_path, client=client)
    first_call_count = client.chat.completions.create.await_count

    summary = await run_pipeline(
        records, passed_path=passed_path, failed_path=failed_path, client=client, force=True
    )

    assert summary["skipped"] == 0
    assert summary["newly_processed"] == 1
    # force did trigger a fresh call, not a skip
    assert client.chat.completions.create.await_count == first_call_count + 1
    assert len(passed_path.read_text().splitlines()) == 1
