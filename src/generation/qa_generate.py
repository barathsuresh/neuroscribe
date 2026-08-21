"""Generate grounded Q&A pairs per patient from structured TumorFeatures via NVIDIA NIM."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from openai import AsyncOpenAI
from tqdm import tqdm

from src.config import REPO_ROOT
from src.extraction.schema import TumorFeatures
from src.generation.client import get_client
from src.generation.generate import _call_model  # shared retrying call + model constant
from src.generation.jsonl_io import append_jsonl, read_jsonl

DEFAULT_FEATURES_DIR = REPO_ROOT / "data" / "processed" / "features"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "synthetic" / "raw" / "qa.jsonl"
DEFAULT_CONCURRENCY = 5

QA_SYSTEM_PROMPT = """You are generating training Q&A pairs for a neuro-oncology \
report assistant, strictly grounded in a structured tumor measurement summary.

Rules:
- Every answer must be derivable directly from the structured data given to you.
- Do not invent clinical history, symptoms, treatment, or prognosis.
- Questions should be the kind a clinician or student might ask about the case \
(e.g. tumor size, location, composition).
- Respond with ONLY a JSON array of 2-3 objects, each with "question" and \
"answer" string fields. No prose outside the JSON array."""


def _build_qa_prompt(features: TumorFeatures) -> str:
    structured = features.model_dump_json(indent=2)
    return (
        "Generate 2-3 grounded question/answer pairs about this case.\n\n"
        f"Structured tumor data:\n{structured}"
    )


def _parse_qa_response(text: str) -> list[dict[str, str]]:
    pairs = json.loads(text)
    if not isinstance(pairs, list):
        raise ValueError("expected a JSON array of Q&A objects")
    return pairs


async def generate_qa_pairs(client: AsyncOpenAI, features: TumorFeatures) -> list[dict[str, str]]:
    prompt = _build_qa_prompt(features)
    text = await _call_model(client, QA_SYSTEM_PROMPT, prompt)
    return _parse_qa_response(text)


def _load_features(path: Path) -> TumorFeatures:
    return TumorFeatures.model_validate_json(path.read_text())


async def run_qa_batch(
    feature_files: list[Path],
    output_path: Path = DEFAULT_OUTPUT_PATH,
    client: AsyncOpenAI | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    limit: int | None = None,
    force: bool = False,
) -> int:
    """Generate Q&A pairs for every patient not already in output_path (checkpointed).

    With force=True, existing rows for patients in feature_files are dropped
    and regenerated instead of skipped.
    """
    if limit is not None:
        feature_files = feature_files[:limit]

    client = client or get_client()

    patient_ids = {_load_features(p).patient_id for p in feature_files}
    existing = read_jsonl(output_path)
    if force:
        kept = [r for r in existing if r["patient_id"] not in patient_ids]
        if len(kept) != len(existing):
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("w") as f:
                for r in kept:
                    f.write(json.dumps(r) + "\n")
        done = {(r["patient_id"],) for r in kept}
    else:
        done = {(r["patient_id"],) for r in existing}

    semaphore = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    generated = 0

    loaded = {p: _load_features(p) for p in feature_files}
    to_do = [p for p in feature_files if (loaded[p].patient_id,) not in done]
    pbar = tqdm(total=len(feature_files), desc="qa_generate", unit="patient")
    pbar.update(len(feature_files) - len(to_do))

    async def _worker(features_path: Path) -> None:
        nonlocal generated
        features = loaded[features_path]
        async with semaphore:
            qa_pairs = await generate_qa_pairs(client, features)
        record = {
            "patient_id": features.patient_id,
            "structured_input": json.loads(features.model_dump_json()),
            "qa_pairs": qa_pairs,
        }
        async with write_lock:
            append_jsonl(output_path, record)
        generated += 1
        pbar.update(1)

    try:
        await asyncio.gather(*[_worker(p) for p in to_do])
    finally:
        pbar.close()
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate grounded Q&A pairs per patient")
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument(
        "--n-patients",
        "--limit",
        type=int,
        default=None,
        dest="limit",
        help="only process first N patient JSONs, sorted by patient_id (default: all). "
        "--limit is an alias, kept for small dev-test runs.",
    )
    parser.add_argument(
        "--patient-ids-file",
        type=Path,
        default=None,
        help="text file, one patient_id per line — restrict the run to exactly these patients "
        "(applied before --n-patients/--limit)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing checkpoint rows for the selected patients instead of skipping",
    )
    args = parser.parse_args()

    feature_files = sorted(args.features_dir.glob("*.json"))
    if not feature_files:
        raise SystemExit(f"no feature JSON files found in {args.features_dir}")

    if args.patient_ids_file is not None:
        wanted = {line.strip() for line in args.patient_ids_file.read_text().splitlines() if line.strip()}
        feature_files = [p for p in feature_files if p.stem in wanted]
        if not feature_files:
            raise SystemExit(f"none of the patient ids in {args.patient_ids_file} matched files in {args.features_dir}")

    count = asyncio.run(
        run_qa_batch(
            feature_files,
            output_path=args.output,
            concurrency=args.concurrency,
            limit=args.limit,
            force=args.force,
        )
    )
    print(f"Generated {count} new Q&A records -> {args.output}")


if __name__ == "__main__":
    main()
