"""Load google/gemma-4-E4B-it + the trained QLoRA adapter for serving.

Base+adapter (via peft), not a merged export: Phase 6 (notebooks/train_qlora.ipynb)
only ever saved the LoRA adapter via model.save_pretrained() — there is no merged
full-weights checkpoint on disk anywhere in this project. Producing one would mean
loading the full-precision base model once just to merge and re-save a second
multi-GB copy, for no serving benefit over PeftModel.from_pretrained(base, adapter)
at request time. Base+adapter is simply what we actually have.

No dedicated GPU is guaranteed outside Colab. This module fails loudly and
specifically rather than silently degrading:
  - CUDA available: real path, 4-bit quantized load.
  - Apple Silicon (MPS): attempted in bf16 (bitsandbytes 4-bit quantization
    doesn't support MPS), logged as a loud, explicit degraded-mode warning —
    expect it to be slow and memory-heavy, not a supported serving target.
  - Neither: raises RuntimeError with the GPU-box setup instructions from
    src/serving/README.md, rather than trying to run generation on plain CPU
    (which would be far too slow to be usable for a multi-billion-param model).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.config import REPO_ROOT
from src.training.prepare_dataset import detect_system_role_support

logger = logging.getLogger("neuroscribe.serving")

BASE_MODEL = "google/gemma-4-E4B-it"
DEFAULT_ADAPTER_PATH = REPO_ROOT / "models" / "qlora_adapter"

NO_GPU_MESSAGE = """\
No CUDA GPU detected, and this is not Apple Silicon either. Generation for a
multi-billion-parameter model is not usable on plain CPU (expect minutes per
request, if it completes at all).

This service needs to run on a machine with a CUDA GPU. See
src/serving/README.md ("Running on a GPU box") for setup steps — the short
version: provision a CUDA machine (e.g. a cloud GPU instance), install
requirements with the `serving` + `training` extras, download the adapter
from Drive to models/qlora_adapter/, and run uvicorn there instead.

/segment and /extract do not need the LLM and will still work on this
machine — only /report, /qa, and /analyze require a GPU."""


@dataclass
class LoadedModel:
    model: torch.nn.Module
    tokenizer: object
    device: str
    degraded: bool  # True if running in the unsupported-but-attempted MPS path
    system_role_supported: bool  # computed once at load, not per-request


def _select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    raise RuntimeError(NO_GPU_MESSAGE)


def load_model(adapter_path: Path | None = None) -> LoadedModel:
    adapter_path = adapter_path or Path(os.getenv("SERVING_ADAPTER_PATH", str(DEFAULT_ADAPTER_PATH)))
    if not adapter_path.exists():
        raise RuntimeError(
            f"Adapter not found at {adapter_path}. Download it from "
            f"MyDrive/neuroscribe/qlora_run/final_adapter/ (saved by notebooks/train_qlora.ipynb "
            f"section 8) and place it there, or set SERVING_ADAPTER_PATH to point elsewhere."
        )

    device = _select_device()
    degraded = device == "mps"

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    if device == "cuda":
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, quantization_config=quant_config, device_map="auto"
        )
    else:
        logger.warning(
            "Running on MPS, not CUDA — bitsandbytes 4-bit quantization is unavailable here. "
            "Loading in bf16 unquantized instead: expect high memory use and slow generation. "
            "This is a degraded fallback, not a supported serving target — see src/serving/README.md."
        )
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16).to(device)

    model = PeftModel.from_pretrained(base, str(adapter_path))
    model.eval()

    system_role_supported, reason = detect_system_role_support(tokenizer)
    logger.info(f"Model loaded on {device} (degraded={degraded}), adapter={adapter_path}")
    logger.info(f"System role supported: {system_role_supported} ({reason})")
    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        device=device,
        degraded=degraded,
        system_role_supported=system_role_supported,
    )
