"""Send one report-generation request and one QA request to the deployed
SageMaker endpoint, using its real response — not a dry run.

Reads the endpoint name from `terraform output -raw endpoint_name` by
default, so it always targets whatever's actually deployed right now.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

import boto3
from botocore.exceptions import ClientError
from transformers import AutoTokenizer

from src.generation.prompts import SYSTEM_PROMPT
from src.serving.pipeline import _to_content_blocks
from src.training.prepare_dataset import detect_system_role_support

# Local copy of the merged model, used only to load its tokenizer/chat
# template — never sent anywhere, just needed to build a prompt string in
# the exact format the model was finetuned on (see _build_prompt_text below).
LOCAL_MODEL_DIR = "models/merged_model"

SAMPLE_FEATURES = {
    "patient_id": "BraTS20_Training_test",
    "necrotic_core_volume_cm3": 3.624,
    "edema_volume_cm3": 7.553,
    "enhancing_tumor_volume_cm3": 10.786,
    "whole_tumor_volume_cm3": 21.963,
    "tumor_core_volume_cm3": 14.41,
    "enhancing_ratio": 0.491,
    "centroid_voxel": [150.9, 171.4, 101.6],
    "hemisphere": "right",
    "lobe": "frontal",
}


def get_endpoint_name_from_terraform() -> str:
    try:
        result = subprocess.run(
            ["terraform", "output", "-raw", "endpoint_name"],
            cwd="infra/terraform",
            capture_output=True,
            text=True,
            check=True,
        )
    except FileNotFoundError:
        raise SystemExit("terraform not found on PATH — install it or pass --endpoint-name directly.")
    except subprocess.CalledProcessError as e:
        raise SystemExit(
            f"`terraform output -raw endpoint_name` failed (is the endpoint applied?): {e.stderr.strip()}"
        ) from e
    name = result.stdout.strip()
    if not name:
        raise SystemExit("terraform output returned an empty endpoint_name.")
    return name


def invoke(client, endpoint_name: str, payload: dict) -> dict:
    try:
        response = client.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType="application/json",
            Body=json.dumps(payload),
        )
    except ClientError as e:
        raise SystemExit(f"Invocation failed: {e}") from e
    return json.loads(response["Body"].read())


def _load_tokenizer():
    return AutoTokenizer.from_pretrained(LOCAL_MODEL_DIR)


def _build_prompt_text(tokenizer, instruction: str, features: dict) -> str:
    # A plain "inputs": "<text>" request without the model's real chat
    # template produced garbage on the real endpoint: the finetuned model
    # was trained on <|turn>role\n...<turn|>-wrapped input, and raw
    # concatenated text with no turn markers made it emit just the
    # turn-close token and stop. Reusing the exact same message-building +
    # apply_chat_template call as src/serving/pipeline.py's _generate (minus
    # the tokenize=True/model.generate parts, since here it's a remote
    # endpoint) reproduces the real training-time prompt format instead.
    # Built inline rather than via pipeline.py's _build_messages, which
    # requires a TumorFeatures pydantic instance for model_dump_json —
    # SAMPLE_FEATURES here is a plain dict, so json.dumps does the same job.
    user_content = f"{instruction}\n\nStructured tumor data:\n{json.dumps(features, indent=2)}"
    system_role_supported, _ = detect_system_role_support(tokenizer)
    if system_role_supported:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
    else:
        messages = [
            {"role": "user", "content": f"[INSTRUCTIONS]\n{SYSTEM_PROMPT}\n\n[DATA]\n{user_content}"}
        ]
    prompt_messages = _to_content_blocks(messages)
    return tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)


def build_report_payload(tokenizer, features: dict, style: str) -> dict:
    instruction = f"Given this tumor segmentation data, write a radiology report in {style} format."
    inputs = _build_prompt_text(tokenizer, instruction, features)
    return {
        "inputs": inputs,
        "parameters": {"max_new_tokens": 400, "temperature": 0.7, "return_full_text": False},
    }


def build_qa_payload(tokenizer, features: dict, question: str) -> dict:
    # Uses SYSTEM_PROMPT (the report one), not qa_generate.py's
    # QA_SYSTEM_PROMPT — see src/serving/pipeline.py::run_qa_stage for why:
    # prepare_dataset.py trained QA rows with the report system prompt, not
    # QA_SYSTEM_PROMPT (that was only used to generate the original teacher
    # QA pairs, a different consumer).
    inputs = _build_prompt_text(tokenizer, question, features)
    return {
        "inputs": inputs,
        "parameters": {"max_new_tokens": 400, "temperature": 0.7, "return_full_text": False},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Send test requests to the deployed SageMaker endpoint")
    parser.add_argument("--endpoint-name", default=None, help="skip terraform output lookup, use this name")
    parser.add_argument("--region", default=None, help="AWS region (default: your configured default)")
    parser.add_argument("--style", default="concise_clinical_note")
    parser.add_argument("--question", default="What proportion of the whole tumor volume is enhancing tumor?")
    args = parser.parse_args()

    endpoint_name = args.endpoint_name or get_endpoint_name_from_terraform()
    print(f"Target endpoint: {endpoint_name}")

    print("Loading local tokenizer (for chat template only, not sent anywhere)...")
    tokenizer = _load_tokenizer()

    client = boto3.client("sagemaker-runtime", region_name=args.region)

    print(f"\n=== Report request (style={args.style}) ===")
    report_payload = build_report_payload(tokenizer, SAMPLE_FEATURES, args.style)
    report_response = invoke(client, endpoint_name, report_payload)
    print(json.dumps(report_response, indent=2))

    print(f"\n=== QA request ===")
    print(f"Question: {args.question}")
    qa_payload = build_qa_payload(tokenizer, SAMPLE_FEATURES, args.question)
    qa_response = invoke(client, endpoint_name, qa_payload)
    print(json.dumps(qa_response, indent=2))


if __name__ == "__main__":
    main()
