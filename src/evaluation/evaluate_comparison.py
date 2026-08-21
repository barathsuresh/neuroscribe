"""Compare the finetuned model against the base model (no LoRA adapter) on
the identical 119 test-set examples, using the exact same scoring pipeline
as evaluate_finetuned.py (imported, not duplicated).

Inputs:
- data/synthetic/final/predictions.jsonl       (finetuned model's outputs)
- data/synthetic/final/predictions_base.jsonl  (base model's outputs, same
  prompts — produced by the "Base-model (no adapter) predictions" cell in
  notebooks/train_qlora.ipynb)

Both files must cover the same patient_id set — this script asserts that.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from openai import AsyncOpenAI

from src.config import REPO_ROOT
from src.evaluation.evaluate_finetuned import (
    DEFAULT_CONCURRENCY,
    ExampleResult,
    evaluate,
    load_predictions,
)
from src.generation.client import get_client

DEFAULT_FINETUNED_PATH = REPO_ROOT / "data" / "synthetic" / "final" / "predictions.jsonl"
DEFAULT_BASE_PATH = REPO_ROOT / "data" / "synthetic" / "final" / "predictions_base.jsonl"
DEFAULT_REPORT_PATH = REPO_ROOT / "results" / "base_vs_finetuned_comparison.md"

ALL_TYPES = ("concise_clinical_note", "detailed_report", "plain_language_summary", "qa")


def _numeric_hallucination_rate(results: list[ExampleResult]) -> float:
    """Fraction of examples with at least one unsupported number — the
    headline metric from the finetuned-only eval, isolated here for the
    direct base-vs-finetuned comparison the task asked for."""
    total = len(results)
    if total == 0:
        return 0.0
    return sum(not r.numeric_passed for r in results) / total * 100


def _avg(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _summary_row(results: list[ExampleResult]) -> dict:
    total = len(results)
    grounded = sum(r.grounded for r in results)
    bert_scores = [r.bert_score_f1 for r in results if r.bert_score_f1 is not None]
    return {
        "n": total,
        "grounded_pct": grounded / total * 100 if total else 0.0,
        "hallucination_pct": _numeric_hallucination_rate(results),
        "rouge_l": _avg([r.rouge_l for r in results]),
        "bert_score": _avg(bert_scores) if bert_scores else None,
    }


def find_improved_cases(
    base_results: list[ExampleResult],
    ft_results: list[ExampleResult],
    base_preds: list[dict],
    ft_preds: list[dict],
    limit: int = 5,
) -> list[dict]:
    """Examples where the base model failed groundedness but the finetuned
    model passed — the clearest direct evidence finetuning helped."""
    base_by_key = {(r.patient_id, r.type): r for r in base_results}
    ft_by_key = {(r.patient_id, r.type): r for r in ft_results}
    base_pred_by_key = {(p["patient_id"], p["type"]): p for p in base_preds}
    ft_pred_by_key = {(p["patient_id"], p["type"]): p for p in ft_preds}

    cases = []
    for key, base_r in base_by_key.items():
        ft_r = ft_by_key.get(key)
        if ft_r is None:
            continue
        if not base_r.grounded and ft_r.grounded:
            cases.append(
                {
                    "patient_id": key[0],
                    "type": key[1],
                    "base_issue": base_r.numeric_issue or base_r.judge_issue,
                    "base_output": base_pred_by_key[key]["model_output"],
                    "finetuned_output": ft_pred_by_key[key]["model_output"],
                    "target": ft_pred_by_key[key]["target_text"],
                }
            )
    return cases[:limit]


def render_markdown(
    base_summary: dict,
    ft_summary: dict,
    base_by_type: dict[str, dict],
    ft_by_type: dict[str, dict],
    improved_cases: list[dict],
) -> str:
    lines = []
    lines.append("# Base vs. finetuned: gemma-4-E4B-it on the neuroscribe test set")
    lines.append("")
    lines.append(f"Same 119 test examples (20 held-out patients), same prompts, same scoring pipeline. "
                 f"Only difference: LoRA adapter loaded (finetuned) vs. `model.disable_adapter()` (base).")
    lines.append("")

    lines.append("## Headline metrics")
    lines.append("")
    lines.append("| Metric | Base model | Finetuned | Delta |")
    lines.append("|---|---|---|---|")
    lines.append(f"| Groundedness pass rate | {base_summary['grounded_pct']:.1f}% | "
                 f"{ft_summary['grounded_pct']:.1f}% | "
                 f"{ft_summary['grounded_pct'] - base_summary['grounded_pct']:+.1f}pp |")
    lines.append(f"| Numeric hallucination rate | {base_summary['hallucination_pct']:.1f}% | "
                 f"{ft_summary['hallucination_pct']:.1f}% | "
                 f"{ft_summary['hallucination_pct'] - base_summary['hallucination_pct']:+.1f}pp |")
    lines.append(f"| ROUGE-L | {base_summary['rouge_l']:.3f} | {ft_summary['rouge_l']:.3f} | "
                 f"{ft_summary['rouge_l'] - base_summary['rouge_l']:+.3f} |")
    if base_summary["bert_score"] is not None and ft_summary["bert_score"] is not None:
        lines.append(f"| BERTScore F1 | {base_summary['bert_score']:.3f} | {ft_summary['bert_score']:.3f} | "
                     f"{ft_summary['bert_score'] - base_summary['bert_score']:+.3f} |")
    lines.append("")

    lines.append("## By row type")
    lines.append("")
    lines.append("| Type | n | Base grounded | FT grounded | Base ROUGE-L | FT ROUGE-L |")
    lines.append("|---|---|---|---|---|---|")
    for t in ALL_TYPES:
        b = base_by_type.get(t)
        f = ft_by_type.get(t)
        if not b or not f or b["n"] == 0 or f["n"] == 0:
            continue
        lines.append(f"| {t} | {b['n']} | {b['grounded_pct']:.1f}% | {f['grounded_pct']:.1f}% | "
                     f"{b['rouge_l']:.3f} | {f['rouge_l']:.3f} |")
    lines.append("")

    lines.append("## Examples where finetuning fixed a base-model groundedness failure")
    lines.append("")
    if not improved_cases:
        lines.append("None found — base model didn't fail groundedness on any example the finetuned "
                     "model passed.")
    else:
        for c in improved_cases:
            lines.append(f"### {c['patient_id']} ({c['type']})")
            lines.append("")
            lines.append(f"**Base model failure**: {c['base_issue']}")
            lines.append("")
            lines.append(f"> **Base output**: {c['base_output']}")
            lines.append("")
            lines.append(f"> **Finetuned output**: {c['finetuned_output']}")
            lines.append("")
            lines.append(f"> **Reference target**: {c['target']}")
            lines.append("")
    lines.append("")

    return "\n".join(lines)


async def main_async(args: argparse.Namespace) -> None:
    ft_preds = load_predictions(args.finetuned)
    base_preds = load_predictions(args.base)

    ft_ids = {p["patient_id"] for p in ft_preds}
    base_ids = {p["patient_id"] for p in base_preds}
    if ft_ids != base_ids:
        missing_from_base = ft_ids - base_ids
        missing_from_ft = base_ids - ft_ids
        raise SystemExit(
            f"Patient id sets don't match between the two prediction files.\n"
            f"In finetuned but not base: {sorted(missing_from_base)[:10]}\n"
            f"In base but not finetuned: {sorted(missing_from_ft)[:10]}\n"
            f"Both files must cover the identical test set for a fair comparison."
        )

    client: AsyncOpenAI = get_client()

    print(f"Scoring {len(base_preds)} base-model predictions...")
    base_results = await evaluate(base_preds, client=client, concurrency=args.concurrency, compute_bert_score=True)

    print(f"Scoring {len(ft_preds)} finetuned-model predictions...")
    ft_results = await evaluate(ft_preds, client=client, concurrency=args.concurrency, compute_bert_score=True)

    base_summary = _summary_row(base_results)
    ft_summary = _summary_row(ft_results)

    base_by_type = {t: _summary_row([r for r in base_results if r.type == t]) for t in ALL_TYPES}
    ft_by_type = {t: _summary_row([r for r in ft_results if r.type == t]) for t in ALL_TYPES}

    improved_cases = find_improved_cases(base_results, ft_results, base_preds, ft_preds, limit=5)

    md = render_markdown(base_summary, ft_summary, base_by_type, ft_by_type, improved_cases)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(md)

    print("\n=== Base vs. finetuned summary ===")
    print(f"groundedness: base {base_summary['grounded_pct']:.1f}%  ->  finetuned {ft_summary['grounded_pct']:.1f}%")
    print(f"hallucination rate: base {base_summary['hallucination_pct']:.1f}%  ->  "
          f"finetuned {ft_summary['hallucination_pct']:.1f}%")
    print(f"ROUGE-L: base {base_summary['rouge_l']:.3f}  ->  finetuned {ft_summary['rouge_l']:.3f}")
    if base_summary["bert_score"] is not None:
        print(f"BERTScore: base {base_summary['bert_score']:.3f}  ->  finetuned {ft_summary['bert_score']:.3f}")
    print(f"\n{len(improved_cases)} clear before/after improvement example(s) found")
    print(f"Report saved to {args.report}")

    args.results_json.parent.mkdir(parents=True, exist_ok=True)
    args.results_json.write_text(
        json.dumps(
            {
                "base": {"overall": base_summary, "by_type": base_by_type},
                "finetuned": {"overall": ft_summary, "by_type": ft_by_type},
                "improved_cases": improved_cases,
            },
            indent=2,
        )
    )
    print(f"Structured results saved to {args.results_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare base vs finetuned model on the test set")
    parser.add_argument("--finetuned", type=Path, default=DEFAULT_FINETUNED_PATH)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument(
        "--results-json", type=Path, default=REPO_ROOT / "results" / "base_vs_finetuned_comparison.json"
    )
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    args = parser.parse_args()

    for path, label in ((args.finetuned, "finetuned"), (args.base, "base")):
        if not path.exists():
            raise SystemExit(
                f"{label} predictions file not found: {path}\n"
                f"Generate it via notebooks/train_qlora.ipynb (section 10 for finetuned, "
                f"section 11 for base), then copy/sync it to this path."
            )

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
