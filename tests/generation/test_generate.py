import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.extraction.schema import TumorFeatures
from src.generation import client as client_module
from src.generation.generate import STYLES, run_batch
from src.generation.jsonl_io import append_jsonl


def _make_features(patient_id: str) -> TumorFeatures:
    return TumorFeatures(
        patient_id=patient_id,
        necrotic_core_volume_cm3=1.0,
        edema_volume_cm3=2.0,
        enhancing_tumor_volume_cm3=0.5,
        whole_tumor_volume_cm3=3.5,
        tumor_core_volume_cm3=1.5,
        enhancing_ratio=0.1428,
        centroid_voxel=(10.0, 10.0, 10.0),
        hemisphere="left",
        lobe="frontal",
    )


def _write_features_file(tmp_path: Path, patient_id: str) -> Path:
    path = tmp_path / f"{patient_id}.json"
    path.write_text(_make_features(patient_id).model_dump_json())
    return path


def _mock_openai_client(response_text: str = "generated report text") -> MagicMock:
    """Fake AsyncOpenAI client — no real network call is ever made."""
    client = MagicMock()
    completion = MagicMock()
    completion.choices = [MagicMock(message=MagicMock(content=response_text))]
    client.chat.completions.create = AsyncMock(return_value=completion)
    return client


def test_missing_api_key_raises_before_any_call(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    # ensure dotenv doesn't pick up a real .env in the repo during the test
    monkeypatch.setattr(client_module, "_env_loaded", True)

    with pytest.raises(RuntimeError, match="NVIDIA_API_KEY"):
        client_module.load_api_key()


@pytest.mark.asyncio
async def test_batching_generates_all_style_combinations(tmp_path):
    feature_files = [_write_features_file(tmp_path, "P1"), _write_features_file(tmp_path, "P2")]
    output_path = tmp_path / "reports.jsonl"
    fake_client = _mock_openai_client()

    count = await run_batch(feature_files, output_path=output_path, client=fake_client, concurrency=2)

    assert count == len(feature_files) * len(STYLES)
    records = [json.loads(line) for line in output_path.read_text().splitlines()]
    assert len(records) == len(feature_files) * len(STYLES)
    seen = {(r["patient_id"], r["style"]) for r in records}
    assert seen == {(pid, style) for pid in ("P1", "P2") for style in STYLES}
    assert fake_client.chat.completions.create.await_count == len(feature_files) * len(STYLES)


@pytest.mark.asyncio
async def test_checkpoint_skips_existing_pairs(tmp_path):
    feature_files = [_write_features_file(tmp_path, "P1"), _write_features_file(tmp_path, "P2")]
    output_path = tmp_path / "reports.jsonl"

    # pre-seed checkpoint: P1/concise_clinical_note already done
    append_jsonl(
        output_path,
        {
            "patient_id": "P1",
            "style": STYLES[0],
            "structured_input": {},
            "generated_text": "already here",
        },
    )

    fake_client = _mock_openai_client()
    count = await run_batch(feature_files, output_path=output_path, client=fake_client, concurrency=2)

    expected_new = len(feature_files) * len(STYLES) - 1
    assert count == expected_new
    assert fake_client.chat.completions.create.await_count == expected_new

    records = [json.loads(line) for line in output_path.read_text().splitlines()]
    assert len(records) == len(feature_files) * len(STYLES)  # 1 pre-seeded + rest generated
    seen = {(r["patient_id"], r["style"]) for r in records}
    assert seen == {(pid, style) for pid in ("P1", "P2") for style in STYLES}


@pytest.mark.asyncio
async def test_limit_flag_restricts_patient_count(tmp_path):
    feature_files = [_write_features_file(tmp_path, f"P{i}") for i in range(5)]
    output_path = tmp_path / "reports.jsonl"
    fake_client = _mock_openai_client()

    count = await run_batch(
        feature_files, output_path=output_path, client=fake_client, concurrency=5, limit=2
    )

    assert count == 2 * len(STYLES)
    records = [json.loads(line) for line in output_path.read_text().splitlines()]
    patients = {r["patient_id"] for r in records}
    assert patients == {"P0", "P1"}
