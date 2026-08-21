"""Chains segmentation -> extraction -> LLM generation, reusing existing
pipeline code directly rather than reimplementing it for serving.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from src.extraction.extract import extract_features
from src.extraction.schema import TumorFeatures
from src.generation.prompts import SYSTEM_PROMPT
from src.segmentation.download_bundle import DEFAULT_BUNDLE_DIR, DEFAULT_BUNDLE_NAME
from src.segmentation.inference import run_segmentation
from src.serving.model_loader import LoadedModel

BUNDLE_ROOT = DEFAULT_BUNDLE_DIR / DEFAULT_BUNDLE_NAME


def _pick_segmentation_device() -> str:
    # MONAI segmentation is far more forgiving of device than the LLM (works
    # fine on MPS, ~8s/patient measured earlier) — no CUDA requirement here.
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

# These two builders must match prepare_dataset.py's _user_content exactly —
# that's the literal format the model was finetuned on, which differs from
# src.generation.prompts.build_user_prompt (that phrasing was only ever used
# to generate the original teacher training data, a different consumer).


def _report_instruction(style: str) -> str:
    return f"Given this tumor segmentation data, write a radiology report in {style} format."


def _build_user_content(instruction: str, features: TumorFeatures) -> str:
    structured_json = features.model_dump_json(indent=2)
    return f"{instruction}\n\nStructured tumor data:\n{structured_json}"


def _to_content_blocks(messages: list[dict]) -> list[dict]:
    """gemma-4-E4B-it's tokenizer is a multimodal-capable Processor whose
    apply_chat_template expects content as a list of {"type": "text", ...}
    blocks, not a plain string — same finding as notebooks/train_qlora.ipynb.
    """
    return [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages]


def _build_messages(instruction: str, features: TumorFeatures, system_role_supported: bool) -> list[dict]:
    user_content = _build_user_content(instruction, features)
    if system_role_supported:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
    merged = f"[INSTRUCTIONS]\n{SYSTEM_PROMPT}\n\n[DATA]\n{user_content}"
    return [{"role": "user", "content": merged}]


def _generate(loaded: LoadedModel, messages: list[dict], max_new_tokens: int = 500) -> str:
    prompt_messages = _to_content_blocks(messages)

    templated = loaded.tokenizer.apply_chat_template(
        prompt_messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
    input_ids = templated["input_ids"] if hasattr(templated, "keys") else templated
    input_ids = input_ids.to(loaded.model.device)
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        output_ids = loaded.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True,
        )
    return loaded.tokenizer.decode(output_ids[0][input_ids.shape[-1] :], skip_special_tokens=True).strip()


def run_segment_stage(
    patient_dir: Path, device: str | None = None, bundle_root: Path = BUNDLE_ROOT
) -> tuple[np.ndarray, float]:
    device = device or _pick_segmentation_device()
    t0 = time.time()
    mask = run_segmentation(patient_dir, bundle_root=bundle_root, device=device)
    return mask, time.time() - t0


def run_extract_stage(
    mask: np.ndarray, affine: np.ndarray, patient_id: str
) -> tuple[TumorFeatures, float]:
    t0 = time.time()
    features = extract_features(mask, affine, patient_id)
    return features, time.time() - t0


def run_report_stage(loaded: LoadedModel, features: TumorFeatures, style: str) -> tuple[str, float]:
    t0 = time.time()
    messages = _build_messages(_report_instruction(style), features, loaded.system_role_supported)
    text = _generate(loaded, messages)
    return text, time.time() - t0


def run_qa_stage(loaded: LoadedModel, features: TumorFeatures, question: str) -> tuple[str, float]:
    t0 = time.time()
    # Uses the report SYSTEM_PROMPT, not qa_generate.py's QA_SYSTEM_PROMPT:
    # prepare_dataset.py's build_messages uses SYSTEM_PROMPT for every row
    # type, QA included (QA_SYSTEM_PROMPT was only ever used when generating
    # the original QA training pairs via the teacher model, a different
    # consumer — same distinction as _report_instruction's note on
    # build_user_prompt above). Matching the training-time format matters
    # more here than which prompt "sounds more correct" for QA.
    messages = _build_messages(question, features, loaded.system_role_supported)
    text = _generate(loaded, messages)
    return text, time.time() - t0
