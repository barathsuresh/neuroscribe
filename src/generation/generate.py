"""Generate synthetic radiology reports from structured TumorFeatures via NVIDIA NIM."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import openai
from openai import AsyncOpenAI
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
from tqdm import tqdm

from src.config import REPO_ROOT
from src.extraction.schema import TumorFeatures
from src.generation.client import NIM_MODEL, get_client
from src.generation.jsonl_io import append_jsonl, read_jsonl
from src.generation.prompts import STYLES, SYSTEM_PROMPT, build_user_prompt

DEFAULT_FEATURES_DIR = REPO_ROOT / "data" / "processed" / "features"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "synthetic" / "raw" / "reports.jsonl"
DEFAULT_CONCURRENCY = 5

_RETRYABLE_ERRORS = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.InternalServerError,  # 5xx
)


@retry(
    retry=retry_if_exception_type(_RETRYABLE_ERRORS),
    wait=wait_exponential(multiplier=1, min=1, max=30),
    stop=stop_after_attempt(5),
    reraise=True,
)
async def _call_model(
    client: AsyncOpenAI,
    system_prompt: str,
    user_prompt: str,
    model: str = NIM_MODEL,
    temperature: float = 0.7,
) -> str:
    response = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
    )
    return response.choices[0].message.content


async def generate_report(client: AsyncOpenAI, features: TumorFeatures, style: str) -> str:
    user_prompt = build_user_prompt(style, features)
    return await _call_model(client, SYSTEM_PROMPT, user_prompt)


def _load_features(path: Path) -> TumorFeatures:
    return TumorFeatures.model_validate_json(path.read_text())


async def run_batch(
    feature_files: list[Path],
    output_path: Path = DEFAULT_OUTPUT_PATH,
    client: AsyncOpenAI | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    limit: int | None = None,
    force: bool = False,
) -> int:
    """Generate reports for every (patient, style) pair not already in output_path.

    Returns the number of newly generated records. Safe to re-run: existing
    (patient_id, style) pairs in output_path are skipped (checkpointing).

    With force=True, existing rows for patients in feature_files are dropped
    and regenerated instead of skipped (patients outside this batch are left
    untouched).
    """
    if limit is not None:
        feature_files = feature_files[:limit]

    client = client or get_client()

    features_by_path = {p: _load_features(p) for p in feature_files}
    batch_patient_ids = {f.patient_id for f in features_by_path.values()}

    existing = read_jsonl(output_path)
    if force:
        kept = [r for r in existing if r["patient_id"] not in batch_patient_ids]
        if len(kept) != len(existing):
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("w") as f:
                for r in kept:
                    f.write(json.dumps(r) + "\n")
        done = {(r["patient_id"], r["style"]) for r in kept}
    else:
        done = {(r["patient_id"], r["style"]) for r in existing}

    semaphore = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    generated = 0

    all_pairs = [(fp, style) for fp in feature_files for style in STYLES]
    to_do = [(fp, style) for fp, style in all_pairs if (features_by_path[fp].patient_id, style) not in done]
    pbar = tqdm(total=len(all_pairs), desc="generate", unit="report")
    pbar.update(len(all_pairs) - len(to_do))  # already-checkpointed pairs

    async def _worker(features_path: Path, style: str) -> None:
        nonlocal generated
        features = features_by_path[features_path]
        async with semaphore:
            text = await generate_report(client, features, style)
        record = {
            "patient_id": features.patient_id,
            "style": style,
            "structured_input": json.loads(features.model_dump_json()),
            "generated_text": text,
        }
        async with write_lock:
            append_jsonl(output_path, record)
        generated += 1
        pbar.update(1)

    try:
        await asyncio.gather(*[_worker(fp, style) for fp, style in to_do])
    finally:
        pbar.close()
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic radiology reports")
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
        "--force",
        action="store_true",
        help="overwrite existing checkpoint rows for the selected patients instead of skipping",
    )
    parser.add_argument(
        "--patient-ids-file",
        type=Path,
        default=None,
        help="text file, one patient_id per line — restrict the run to exactly these patients "
        "(applied before --n-patients/--limit)",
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
        run_batch(
            feature_files,
            output_path=args.output,
            concurrency=args.concurrency,
            limit=args.limit,
            force=args.force,
        )
    )
    print(f"Generated {count} new records -> {args.output}")


if __name__ == "__main__":
    main()
