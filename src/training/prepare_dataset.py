"""Assemble validated synthetic reports + QA pairs into a HuggingFace
datasets-format chat dataset, ready for QLoRA finetuning with TRL's
SFTTrainer.

Source: data/synthetic/validated/passed.jsonl (report rows with
generated_text + row_type="report", QA rows with question/answer +
row_type="qa" — see src/validation/pipeline.py for the shape).

Splits by PATIENT ID, not by example: a patient's 3 report styles + QA
pairs must all land in the same split, or the model could see near-
identical structured data at train and eval time.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from datasets import Dataset, DatasetDict
from dotenv import load_dotenv
from transformers import AutoTokenizer

from src.config import REPO_ROOT
from src.generation.prompts import SYSTEM_PROMPT

DEFAULT_INPUT_PATH = REPO_ROOT / "data" / "synthetic" / "validated" / "passed.jsonl"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "synthetic" / "final"
TOKENIZER_MODEL = "google/gemma-4-E4B-it"

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1


# ---------------------------------------------------------------------------
# tokenizer + chat-template capability detection
# ---------------------------------------------------------------------------


def load_tokenizer(model_id: str = TOKENIZER_MODEL) -> AutoTokenizer:
    """Tokenizer-only load (no model weights). Gemma is gated on HF — needs
    HF_TOKEN with license acceptance for google/gemma-4-E4B-it.
    """
    load_dotenv(REPO_ROOT / ".env")
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN is not set. Gemma is a gated model — accept the license at "
            f"https://huggingface.co/{model_id}, then set HF_TOKEN in .env."
        )
    return AutoTokenizer.from_pretrained(model_id, use_fast=True, token=token)


def detect_system_role_support(tokenizer: AutoTokenizer) -> tuple[bool, str]:
    """Empirically check whether this tokenizer's chat template renders a
    system message as its own turn, or silently folds it into the first user
    turn (the historical Gemma 1-3 behavior). Never assumed from prior model
    versions — rendered output is inspected directly.
    """
    sys_marker = "__SYSTEM_ROLE_PROBE__"
    user_marker = "__USER_ROLE_PROBE__"

    try:
        rendered = tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_marker}, {"role": "user", "content": user_marker}],
            tokenize=False,
            add_generation_prompt=False,
        )
    except Exception as e:  # noqa: BLE001 — template may reject "system" outright
        return False, f"apply_chat_template raised on a system-role message: {e!r}"

    if sys_marker not in rendered:
        return False, f"system content dropped entirely from rendered output: {rendered!r}"

    # Template-agnostic: look for a literal "system" role tag immediately
    # preceding the system content, whatever that template's own tag syntax
    # is (e.g. "<|turn>system", "<start_of_turn>system", "<|system|>", ...).
    # A template that silently merges system into the user turn (the
    # historical behavior on older Gemma versions) won't emit this tag at
    # all — the content is preceded by a "user" tag instead.
    idx = rendered.index(sys_marker)
    prefix = rendered[max(0, idx - 30) : idx]
    if "system" in prefix.lower():
        return True, f"a 'system' role tag precedes the system content: {prefix!r}"
    return False, f"no 'system' role tag found near the system content (preceding text: {prefix!r})"


# ---------------------------------------------------------------------------
# record loading + chat message construction
# ---------------------------------------------------------------------------


def load_records(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _type_label(row: dict) -> str:
    return row["style"] if row["row_type"] == "report" else "qa"


def _user_content(row: dict) -> str:
    structured_json = json.dumps(row["structured_input"], indent=2)
    if row["row_type"] == "report":
        instruction = f"Given this tumor segmentation data, write a radiology report in {row['style']} format."
    else:
        instruction = row["question"]
    return f"{instruction}\n\nStructured tumor data:\n{structured_json}"


def _assistant_content(row: dict) -> str:
    return row["generated_text"] if row["row_type"] == "report" else row["answer"]


def build_messages(row: dict, system_role_supported: bool) -> list[dict[str, str]]:
    user_content = _user_content(row)
    assistant_content = _assistant_content(row)

    if system_role_supported:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]
    merged_user = f"[INSTRUCTIONS]\n{SYSTEM_PROMPT}\n\n[DATA]\n{user_content}"
    return [
        {"role": "user", "content": merged_user},
        {"role": "assistant", "content": assistant_content},
    ]


# ---------------------------------------------------------------------------
# patient-level split
# ---------------------------------------------------------------------------


def split_patient_ids(
    patient_ids: list[str],
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    seed: int = 42,
) -> dict[str, set[str]]:
    ids = sorted(set(patient_ids))
    random.Random(seed).shuffle(ids)

    n = len(ids)
    n_train = round(n * train_ratio)
    n_val = round(n * val_ratio)

    return {
        "train": set(ids[:n_train]),
        "val": set(ids[n_train : n_train + n_val]),
        "test": set(ids[n_train + n_val :]),
    }


def assert_no_leakage(split_ids: dict[str, set[str]]) -> None:
    train, val, test = split_ids["train"], split_ids["val"], split_ids["test"]
    overlaps = [
        ("train", "val", train & val),
        ("train", "test", train & test),
        ("val", "test", val & test),
    ]
    for a, b, overlap in overlaps:
        if overlap:
            raise AssertionError(f"patient_id leakage between {a} and {b}: {sorted(overlap)}")


# ---------------------------------------------------------------------------
# assembly + stats
# ---------------------------------------------------------------------------


def build_dataset(
    records: list[dict],
    tokenizer: AutoTokenizer,
    system_role_supported: bool,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    seed: int = 42,
) -> tuple[DatasetDict, dict[str, set[str]]]:
    split_ids = split_patient_ids([r["patient_id"] for r in records], train_ratio, val_ratio, seed)
    assert_no_leakage(split_ids)

    id_to_split = {}
    for split_name, ids in split_ids.items():
        for pid in ids:
            id_to_split[pid] = split_name

    rows_by_split: dict[str, list[dict]] = defaultdict(list)
    for row in records:
        messages = build_messages(row, system_role_supported)
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        token_length = len(tokenizer(text, add_special_tokens=False)["input_ids"])

        rows_by_split[id_to_split[row["patient_id"]]].append(
            {
                "patient_id": row["patient_id"],
                "type": _type_label(row),
                "messages": messages,
                "text": text,
                "token_length": token_length,
            }
        )

    dataset_dict = DatasetDict(
        {split: Dataset.from_list(rows) for split, rows in rows_by_split.items() if rows}
    )
    return dataset_dict, split_ids


def print_stats(dataset_dict: DatasetDict, split_ids: dict[str, set[str]], system_role_supported: bool) -> None:
    print("\n=== dataset assembly summary ===")
    print(f"tokenizer: {TOKENIZER_MODEL}")
    print(f"system role natively supported: {system_role_supported}")

    for split_name in ("train", "val", "test"):
        if split_name not in dataset_dict:
            print(f"\n{split_name}: 0 rows (0 patients)")
            continue
        ds = dataset_dict[split_name]
        type_counts = Counter(ds["type"])
        lengths = ds["token_length"]
        print(f"\n{split_name}: {len(ds)} rows, {len(split_ids[split_name])} patients")
        for type_name in ("concise_clinical_note", "detailed_report", "plain_language_summary", "qa"):
            if type_name in type_counts:
                print(f"  {type_name}: {type_counts[type_name]}")
        print(f"  token length: avg={sum(lengths)/len(lengths):.1f} max={max(lengths)}")

    assert_no_leakage(split_ids)
    print("\npatient_id leakage check: PASSED (no patient in more than one split)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble validated reports+QA into an HF chat dataset")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tokenizer", default=TOKENIZER_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=TRAIN_RATIO)
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"input not found: {args.input}")

    print(f"Loading tokenizer {args.tokenizer} (tokenizer-only, no model weights)...")
    tokenizer = load_tokenizer(args.tokenizer)

    supported, reason = detect_system_role_support(tokenizer)
    print(f"\nSystem-role support check for {args.tokenizer}:")
    print(f"  -> {'SUPPORTED' if supported else 'NOT supported'}: {reason}")
    if not supported:
        print(
            "  Adjustment: system prompt will be prepended into the first user turn as "
            "'[INSTRUCTIONS]\\n{system}\\n\\n[DATA]\\n{user}' instead of using a separate system role."
        )

    records = load_records(args.input)
    print(f"\nLoaded {len(records)} validated rows from {args.input}")

    dataset_dict, split_ids = build_dataset(
        records, tokenizer, supported, train_ratio=args.train_ratio, val_ratio=args.val_ratio, seed=args.seed
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_dict.save_to_disk(str(args.output_dir))
    for split_name, ds in dataset_dict.items():
        jsonl_path = args.output_dir / f"{split_name}.jsonl"
        ds.to_json(str(jsonl_path))

    print_stats(dataset_dict, split_ids, supported)
    print(f"\nSaved dataset to {args.output_dir}")


if __name__ == "__main__":
    main()
