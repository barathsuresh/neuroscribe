"""Score the finetuned model's predictions on the held-out test set.

Reads predictions.jsonl (patient_id, type, prompt_instruction, structured_input,
model_output, target_text) — produced by the "Generate predictions for the full
test set" cell in notebooks/train_qlora.ipynb — and reports:

1. Groundedness: the SAME two-layer check (src/validation/numeric_check.py +
   llm_judge.py) that filtered the training data, now applied to the
   finetuned model's own generations. Answers "did it learn to stay grounded,"
   not just "does it read plausibly."
2. Similarity vs the teacher's reference text: ROUGE-L and BERTScore, to catch
   quality regressions even when grounding is technically fine (e.g. terser
   or differently-structured output than the teacher produced).
"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path

from openai import AsyncOpenAI
from rouge_score import rouge_scorer
from tqdm import tqdm

from src.config import REPO_ROOT
from src.generation.client import get_client
from src.validation.llm_judge import judge_qa_answer, judge_report
from src.validation.numeric_check import check_numeric_grounding

DEFAULT_PREDICTIONS_PATH = REPO_ROOT / "data" / "synthetic" / "final" / "predictions.jsonl"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "synthetic" / "final" / "eval_results.json"
DEFAULT_CONCURRENCY = 3

_rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


@dataclass
class ExampleResult:
    patient_id: str
    type: str
    numeric_passed: bool
    numeric_issue: str | None
    judge_passed: bool
    judge_issue: str | None
    grounded: bool
    rouge_l: float
    bert_score_f1: float | None = None


def load_predictions(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def rouge_l(prediction: str, reference: str) -> float:
    return _rouge.score(reference, prediction)["rougeL"].fmeasure


async def score_groundedness(client: AsyncOpenAI, record: dict) -> tuple[bool, str | None, bool, str | None]:
    structured = record["structured_input"]
    text = record["model_output"]

    numeric_result = check_numeric_grounding(text, structured)
    if not numeric_result.passed:
        return False, f"unsupported numbers: {numeric_result.unsupported_numbers}", False, None

    if record["type"] == "qa":
        judge_result = await judge_qa_answer(client, record["prompt_instruction"], text, structured)
    else:
        judge_result = await judge_report(client, text, structured)

    judge_issue = "; ".join(judge_result.issues) if not judge_result.passed else None
    return True, None, judge_result.passed, judge_issue


async def evaluate(
    predictions: list[dict],
    client: AsyncOpenAI | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    compute_bert_score: bool = True,
) -> list[ExampleResult]:
    client = client or get_client()
    semaphore = asyncio.Semaphore(concurrency)
    results: list[ExampleResult | None] = [None] * len(predictions)

    async def _worker(i: int, record: dict) -> None:
        async with semaphore:
            numeric_passed, numeric_issue, judge_passed, judge_issue = await score_groundedness(client, record)
        results[i] = ExampleResult(
            patient_id=record["patient_id"],
            type=record["type"],
            numeric_passed=numeric_passed,
            numeric_issue=numeric_issue,
            judge_passed=judge_passed if numeric_passed else False,
            judge_issue=judge_issue,
            grounded=numeric_passed and judge_passed,
            rouge_l=rouge_l(record["model_output"], record["target_text"]),
        )

    pbar = tqdm(total=len(predictions), desc="groundedness", unit="example")

    async def _tracked_worker(i: int, record: dict) -> None:
        await _worker(i, record)
        pbar.update(1)

    try:
        await asyncio.gather(*[_tracked_worker(i, r) for i, r in enumerate(predictions)])
    finally:
        pbar.close()

    if compute_bert_score:
        try:
            import bert_score

            preds = [r["model_output"] for r in predictions]
            refs = [r["target_text"] for r in predictions]
            print("Computing BERTScore (downloads a scoring model on first run)...")
            _, _, f1 = bert_score.score(preds, refs, lang="en", verbose=False)
            for i, score in enumerate(f1.tolist()):
                results[i].bert_score_f1 = score
        except ImportError:
            print("bert-score not installed — skipping BERTScore (pip install bert-score).")

    return results  # type: ignore[return-value]


def print_summary(results: list[ExampleResult]) -> None:
    total = len(results)
    numeric_pass = sum(r.numeric_passed for r in results)
    judge_pass = sum(r.judge_passed for r in results if r.numeric_passed)
    grounded = sum(r.grounded for r in results)
    avg_rouge = sum(r.rouge_l for r in results) / total if total else 0.0
    bert_scores = [r.bert_score_f1 for r in results if r.bert_score_f1 is not None]
    avg_bert = sum(bert_scores) / len(bert_scores) if bert_scores else None

    print("\n=== Finetuned model evaluation (test set) ===")
    print(f"total examples: {total}")
    print(f"numeric_check pass: {numeric_pass}/{total} ({numeric_pass/total*100:.1f}%)")
    numeric_passers = [r for r in results if r.numeric_passed]
    if numeric_passers:
        print(f"llm_judge pass (of numeric passers): {judge_pass}/{len(numeric_passers)} "
              f"({judge_pass/len(numeric_passers)*100:.1f}%)")
    print(f"overall grounded (both layers): {grounded}/{total} ({grounded/total*100:.1f}%)")
    print(f"avg ROUGE-L: {avg_rouge:.3f}")
    if avg_bert is not None:
        print(f"avg BERTScore F1: {avg_bert:.3f}")

    print("\nby type:")
    types = sorted(set(r.type for r in results))
    for t in types:
        subset = [r for r in results if r.type == t]
        n = len(subset)
        g = sum(r.grounded for r in subset)
        avg_r = sum(r.rouge_l for r in subset) / n
        print(f"  {t:<24} n={n:<4} grounded={g}/{n} ({g/n*100:.1f}%)  avg_rouge_l={avg_r:.3f}")

    ungrounded = [r for r in results if not r.grounded]
    if ungrounded:
        print(f"\n{len(ungrounded)} ungrounded example(s):")
        for r in ungrounded[:10]:
            reason = r.numeric_issue or r.judge_issue
            print(f"  {r.patient_id} ({r.type}): {reason}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate finetuned model predictions on the test set")
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--no-bert-score", action="store_true", help="skip BERTScore (slower, downloads a model)")
    args = parser.parse_args()

    if not args.predictions.exists():
        raise SystemExit(
            f"predictions file not found: {args.predictions}\n"
            f"Generate it first via the 'Generate predictions for the full test set' cell "
            f"in notebooks/train_qlora.ipynb, then copy/sync it to this path."
        )

    predictions = load_predictions(args.predictions)
    print(f"Loaded {len(predictions)} predictions from {args.predictions}")

    results = asyncio.run(
        evaluate(predictions, concurrency=args.concurrency, compute_bert_score=not args.no_bert_score)
    )

    print_summary(results)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps([r.__dict__ for r in results], indent=2))
    print(f"\nFull per-example results saved to {args.output}")


if __name__ == "__main__":
    main()
