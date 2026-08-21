"""Two-layer validation pipeline: numeric grounding check, then LLM judge.

Filters synthetic reports and Q&A pairs from data/synthetic/raw/*.jsonl
before they enter the training set, splitting them into
data/synthetic/validated/passed.jsonl and .../failed.jsonl (each row tagged
with row_type "report" or "qa", failures also get a reason + issue).

Report rows (generated_text) and QA rows (qa_pairs, one row per patient with
2-3 pairs) have different shapes but share the same two validation layers:
numeric_check.check_numeric_grounding is generic over any (text,
structured_input) pair, so it's reused as-is for QA answers — only the LLM
judge needed a QA-specific prompt (llm_judge.judge_qa_answer).
"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

from openai import AsyncOpenAI
from tqdm import tqdm

from src.config import REPO_ROOT
from src.generation.client import get_client
from src.generation.jsonl_io import append_jsonl, read_jsonl
from src.validation.llm_judge import judge_qa_answer, judge_report
from src.validation.numeric_check import check_numeric_grounding

DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "synthetic" / "raw"
DEFAULT_PASSED_PATH = REPO_ROOT / "data" / "synthetic" / "validated" / "passed.jsonl"
DEFAULT_FAILED_PATH = REPO_ROOT / "data" / "synthetic" / "validated" / "failed.jsonl"
DEFAULT_CONCURRENCY = 5

NUMERIC_CHECK_FAILED = "numeric_check_failed"
LLM_JUDGE_FAILED = "llm_judge_failed"

ROW_TYPE_REPORT = "report"
ROW_TYPE_QA = "qa"
ALL_ROW_TYPES = (ROW_TYPE_REPORT, ROW_TYPE_QA)


@dataclass
class ValidationOutcome:
    passed: bool
    reason: str | None = None
    issue: str | None = None


def _load_records(input_dir: Path, row_types: tuple[str, ...] = ALL_ROW_TYPES) -> list[dict]:
    """Read every *.jsonl in input_dir. Report rows pass through as-is (tagged
    row_type="report"). QA rows are flattened: one row per (patient, qa_pair)
    (tagged row_type="qa"), since each pair is validated independently.
    """
    records: list[dict] = []
    for path in sorted(input_dir.glob("*.jsonl")):
        with path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "generated_text" in row and ROW_TYPE_REPORT in row_types:
                    records.append({**row, "row_type": ROW_TYPE_REPORT})
                elif "qa_pairs" in row and ROW_TYPE_QA in row_types:
                    for i, pair in enumerate(row["qa_pairs"]):
                        records.append(
                            {
                                "patient_id": row["patient_id"],
                                "structured_input": row["structured_input"],
                                "qa_index": i,
                                "question": pair["question"],
                                "answer": pair["answer"],
                                "row_type": ROW_TYPE_QA,
                            }
                        )
    return records


async def validate_record(client: AsyncOpenAI, record: dict) -> ValidationOutcome:
    structured = record["structured_input"]

    if record["row_type"] == ROW_TYPE_QA:
        text = record["answer"]
        numeric_result = check_numeric_grounding(text, structured)
        if not numeric_result.passed:
            issue = f"unsupported numbers: {numeric_result.unsupported_numbers}"
            return ValidationOutcome(False, NUMERIC_CHECK_FAILED, issue)

        judge_result = await judge_qa_answer(client, record["question"], text, structured)
        if not judge_result.passed:
            issue = "; ".join(judge_result.issues) or "llm judge flagged an unsupported claim"
            return ValidationOutcome(False, LLM_JUDGE_FAILED, issue)
        return ValidationOutcome(True)

    text = record["generated_text"]
    numeric_result = check_numeric_grounding(text, structured)
    if not numeric_result.passed:
        issue = f"unsupported numbers: {numeric_result.unsupported_numbers}"
        return ValidationOutcome(False, NUMERIC_CHECK_FAILED, issue)

    judge_result = await judge_report(client, text, structured)
    if not judge_result.passed:
        issue = "; ".join(judge_result.issues) or "llm judge flagged an unsupported claim"
        return ValidationOutcome(False, LLM_JUDGE_FAILED, issue)

    return ValidationOutcome(True)


def _existing_row_type(row: dict) -> str:
    """Older passed/failed rows predate the row_type field — infer it for backward compat."""
    return row.get("row_type") or (ROW_TYPE_QA if "qa_pairs" in row or "question" in row else ROW_TYPE_REPORT)


def _record_key(row: dict) -> tuple:
    """Stable identity for a record, used to check whether it's already been
    validated (pass or fail) in a prior run — so a rerun resumes instead of
    reprocessing everything from scratch.
    """
    row_type = _existing_row_type(row)
    if row_type == ROW_TYPE_QA:
        return (row_type, row["patient_id"], row.get("qa_index"))
    return (row_type, row["patient_id"], row.get("style"))


async def run_pipeline(
    records: list[dict],
    passed_path: Path = DEFAULT_PASSED_PATH,
    failed_path: Path = DEFAULT_FAILED_PATH,
    client: AsyncOpenAI | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    limit: int | None = None,
    row_types: tuple[str, ...] = ALL_ROW_TYPES,
    force: bool = False,
) -> dict:
    """Validate records and update passed_path/failed_path.

    Only rows whose row_type is in `row_types` are touched: existing rows of
    other types already in passed_path/failed_path are always preserved.

    Checkpointed by default: a record already present (pass or fail) in a
    prior run is skipped, so an interrupted run (e.g. a rate-limit crash)
    resumes instead of reprocessing everything from scratch. Pass force=True
    to drop and re-validate every record of the selected row_types instead
    (e.g. after a fix to the validation logic itself).
    """
    if limit is not None:
        records = records[:limit]

    passed_path.parent.mkdir(parents=True, exist_ok=True)
    failed_path.parent.mkdir(parents=True, exist_ok=True)
    existing_passed = read_jsonl(passed_path)
    existing_failed = read_jsonl(failed_path)

    if force:
        preserved_passed = [{**r, "row_type": _existing_row_type(r)} for r in existing_passed if _existing_row_type(r) not in row_types]
        preserved_failed = [{**r, "row_type": _existing_row_type(r)} for r in existing_failed if _existing_row_type(r) not in row_types]
        to_process = records
        skipped = 0
    else:
        preserved_passed = [{**r, "row_type": _existing_row_type(r)} for r in existing_passed]
        preserved_failed = [{**r, "row_type": _existing_row_type(r)} for r in existing_failed]
        done_keys = {_record_key(r) for r in preserved_passed + preserved_failed}
        to_process = [r for r in records if _record_key(r) not in done_keys]
        skipped = len(records) - len(to_process)

    for path, preserved in ((passed_path, preserved_passed), (failed_path, preserved_failed)):
        with path.open("w") as f:
            for r in preserved:
                f.write(json.dumps(r) + "\n")

    client = client or get_client()
    semaphore = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()

    new_results = {"passed": 0, "failed": {NUMERIC_CHECK_FAILED: 0, LLM_JUDGE_FAILED: 0}}
    pbar = tqdm(total=len(to_process), desc="validate", unit="row")
    pbar.set_postfix_str(f"{skipped} already done" if skipped else "")

    async def _worker(record: dict) -> None:
        async with semaphore:
            outcome = await validate_record(client, record)
        async with write_lock:
            if outcome.passed:
                append_jsonl(passed_path, record)
                new_results["passed"] += 1
            else:
                append_jsonl(failed_path, {**record, "reason": outcome.reason, "issue": outcome.issue})
                new_results["failed"][outcome.reason] += 1
        pbar.update(1)

    try:
        await asyncio.gather(*[_worker(r) for r in to_process])
    finally:
        pbar.close()

    # Recompute cumulative stats from final on-disk state (not just this run's
    # new work) so pass rate is accurate across resumed runs, restricted to
    # the row_types this call touched.
    final_passed = [r for r in read_jsonl(passed_path) if _existing_row_type(r) in row_types]
    final_failed = [r for r in read_jsonl(failed_path) if _existing_row_type(r) in row_types]
    failed_by_reason = {NUMERIC_CHECK_FAILED: 0, LLM_JUDGE_FAILED: 0}
    for r in final_failed:
        failed_by_reason[r["reason"]] = failed_by_reason.get(r["reason"], 0) + 1

    return {
        "total": len(final_passed) + len(final_failed),
        "skipped": skipped,
        "newly_processed": len(to_process),
        "passed": len(final_passed),
        "failed": failed_by_reason,
    }


def print_summary(summary: dict) -> None:
    total = summary["total"]
    passed = summary["passed"]
    failed_numeric = summary["failed"][NUMERIC_CHECK_FAILED]
    failed_judge = summary["failed"][LLM_JUDGE_FAILED]
    pass_rate = (passed / total * 100) if total else 0.0

    print("=== Validation summary ===")
    print(f"total rows processed: {total}")
    if summary.get("skipped"):
        print(f"  (of which {summary['newly_processed']} newly validated, {summary['skipped']} already done and skipped)")
    print(f"passed: {passed}")
    print(f"failed (numeric_check_failed): {failed_numeric}")
    print(f"failed (llm_judge_failed): {failed_judge}")
    print(f"pass rate: {pass_rate:.1f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate synthetic reports and QA pairs before training")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--passed-output", type=Path, default=DEFAULT_PASSED_PATH)
    parser.add_argument("--failed-output", type=Path, default=DEFAULT_FAILED_PATH)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--limit", type=int, default=None, help="only process first N records")
    parser.add_argument(
        "--row-types",
        choices=[ROW_TYPE_REPORT, ROW_TYPE_QA, "both"],
        default="both",
        help="which row type(s) to validate this run (default: both). "
        "Rows of the other type already in passed/failed output are left untouched.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-validate every record of the selected row_types instead of skipping "
        "ones already validated in a prior run (default: checkpointed, skips already-done)",
    )
    args = parser.parse_args()

    row_types = ALL_ROW_TYPES if args.row_types == "both" else (args.row_types,)

    records = _load_records(args.input_dir, row_types=row_types)
    if not records:
        raise SystemExit(f"no {'/'.join(row_types)} records found in {args.input_dir}")

    summary = asyncio.run(
        run_pipeline(
            records,
            passed_path=args.passed_output,
            failed_path=args.failed_output,
            concurrency=args.concurrency,
            limit=args.limit,
            row_types=row_types,
            force=args.force,
        )
    )
    print_summary(summary)


if __name__ == "__main__":
    main()
