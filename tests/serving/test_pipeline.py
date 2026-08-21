"""Tests for src/serving/pipeline.py's message-building logic — no real
model needed, since these test what gets constructed before generation.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.extraction.schema import TumorFeatures
from src.generation.prompts import SYSTEM_PROMPT
from src.generation.qa_generate import QA_SYSTEM_PROMPT
from src.serving import pipeline
from src.serving.model_loader import LoadedModel

FEATURES = TumorFeatures(
    patient_id="P1",
    necrotic_core_volume_cm3=1.0,
    edema_volume_cm3=1.0,
    enhancing_tumor_volume_cm3=1.0,
    whole_tumor_volume_cm3=3.0,
    tumor_core_volume_cm3=2.0,
    enhancing_ratio=0.33,
    centroid_voxel=(1.0, 1.0, 1.0),
    hemisphere="left",
    lobe="frontal",
)


def _fake_loaded_model(system_role_supported: bool) -> LoadedModel:
    return LoadedModel(
        model=MagicMock(),
        tokenizer=MagicMock(),
        device="cpu",
        degraded=False,
        system_role_supported=system_role_supported,
    )


def test_qa_stage_uses_report_system_prompt_not_qa_system_prompt():
    """Regression test: prepare_dataset.py trains QA rows with the report
    SYSTEM_PROMPT, not qa_generate.py's QA_SYSTEM_PROMPT (that's only used
    when generating the original teacher QA pairs, a different consumer).
    Using the wrong one at inference time is a real prompt/training
    mismatch — this was caught and fixed once already; guard against it
    regressing.
    """
    loaded = _fake_loaded_model(system_role_supported=True)
    captured = {}

    def fake_generate(loaded_model, messages, max_new_tokens=500):
        captured["messages"] = messages
        return "fake answer"

    with patch.object(pipeline, "_generate", side_effect=fake_generate):
        pipeline.run_qa_stage(loaded, FEATURES, "What is the whole tumor volume?")

    system_message = next(m for m in captured["messages"] if m["role"] == "system")
    assert system_message["content"] == SYSTEM_PROMPT
    assert system_message["content"] != QA_SYSTEM_PROMPT


def test_qa_stage_merges_prompt_when_system_role_unsupported():
    loaded = _fake_loaded_model(system_role_supported=False)
    captured = {}

    def fake_generate(loaded_model, messages, max_new_tokens=500):
        captured["messages"] = messages
        return "fake answer"

    with patch.object(pipeline, "_generate", side_effect=fake_generate):
        pipeline.run_qa_stage(loaded, FEATURES, "What is the whole tumor volume?")

    assert len(captured["messages"]) == 1
    assert captured["messages"][0]["role"] == "user"
    assert SYSTEM_PROMPT in captured["messages"][0]["content"]
    assert "[INSTRUCTIONS]" in captured["messages"][0]["content"]
    assert "[DATA]" in captured["messages"][0]["content"]


def test_report_stage_uses_style_instruction_and_system_prompt():
    loaded = _fake_loaded_model(system_role_supported=True)
    captured = {}

    def fake_generate(loaded_model, messages, max_new_tokens=500):
        captured["messages"] = messages
        return "fake report"

    with patch.object(pipeline, "_generate", side_effect=fake_generate):
        pipeline.run_report_stage(loaded, FEATURES, "concise_clinical_note")

    system_message = next(m for m in captured["messages"] if m["role"] == "system")
    user_message = next(m for m in captured["messages"] if m["role"] == "user")
    assert system_message["content"] == SYSTEM_PROMPT
    assert "concise_clinical_note" in user_message["content"]
    assert "Structured tumor data:" in user_message["content"]
