"""Benchmark /analyze against 5 real test-set patients: p50/p95 latency per
pipeline stage (segmentation, extraction, generation, total).

Needs the LLM loaded (a GPU box, or MPS in the documented degraded mode —
see src/serving/README.md) since /analyze requires generation. Run the
service first: uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import httpx

from src.config import REPO_ROOT

RAW_ROOT = REPO_ROOT / "data" / "raw" / "brats2020" / "BraTS2020_TrainingData" / "MICCAI_BraTS2020_TrainingData"
DEFAULT_URL = "http://localhost:8000"
DEFAULT_PATIENTS = [
    "BraTS20_Training_001",
    "BraTS20_Training_002",
    "BraTS20_Training_003",
    "BraTS20_Training_004",
    "BraTS20_Training_005",
]
STAGES = ("segmentation_s", "extraction_s", "generation_s", "total_s")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(len(values) - 1, int(round(pct / 100 * (len(values) - 1))))
    return values[idx]


def _find_modality_files(patient_id: str) -> dict[str, Path]:
    patient_dir = RAW_ROOT / patient_id
    return {mod: patient_dir / f"{patient_id}_{mod}.nii" for mod in ("t1", "t1ce", "t2", "flair")}


def run_one(client: httpx.Client, base_url: str, patient_id: str, style: str) -> dict | None:
    modality_files = _find_modality_files(patient_id)
    missing = [p for p in modality_files.values() if not p.exists()]
    if missing:
        print(f"  skipping {patient_id}: missing {missing}")
        return None

    files = {mod: (path.name, path.open("rb"), "application/octet-stream") for mod, path in modality_files.items()}
    r = client.post(
        f"{base_url}/analyze",
        data={"patient_id": patient_id, "style": style},
        files=files,
        timeout=300.0,
    )
    if r.status_code != 200:
        print(f"  {patient_id} FAILED: {r.status_code} {r.text[:300]}")
        return None
    return r.json()["timings"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark /analyze latency by stage")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--patients", nargs="+", default=DEFAULT_PATIENTS)
    parser.add_argument("--style", default="concise_clinical_note")
    args = parser.parse_args()

    print(f"Benchmarking {args.url}/analyze against {len(args.patients)} patients...")
    timings_by_stage: dict[str, list[float]] = {s: [] for s in STAGES}
    n_ok = 0

    with httpx.Client() as client:
        try:
            health = client.get(f"{args.url}/health", timeout=10.0).json()
        except httpx.ConnectError:
            raise SystemExit(f"Could not reach {args.url} — is the service running? (uvicorn src.serving.app:app)")
        if not health["llm_loaded"] and not health["llm_load_attempted"]:
            print(
                "LLM not loaded yet on the server — it's loaded lazily on the first /report/qa/analyze "
                "call, so the first patient below will eat the load latency too (not representative of "
                "steady-state timing, only the rest are)."
            )
        elif not health["llm_loaded"]:
            raise SystemExit(
                f"LLM previously failed to load on the server ({health['llm_error']}). "
                f"/analyze needs it — see src/serving/README.md."
            )

        first_call_pays_load_latency = not health["llm_loaded"]  # true only if not yet attempted
        for i, patient_id in enumerate(args.patients):
            print(f"running {patient_id}...")
            result = run_one(client, args.url, patient_id, args.style)
            if result is None:
                continue
            n_ok += 1
            is_first = i == 0 and first_call_pays_load_latency
            if is_first:
                print(f"  {' '.join(f'{s}={result[s]:.2f}s' for s in STAGES)}  (excluded from stats: model-load latency)")
                continue
            for stage in STAGES:
                timings_by_stage[stage].append(result[stage])
            print(f"  {' '.join(f'{s}={result[s]:.2f}s' for s in STAGES)}")

    print(f"\n=== Benchmark summary ({n_ok}/{len(args.patients)} succeeded) ===")
    print(f"{'stage':<16}{'p50':>10}{'p95':>10}{'mean':>10}")
    for stage in STAGES:
        values = timings_by_stage[stage]
        if not values:
            continue
        p50 = _percentile(values, 50)
        p95 = _percentile(values, 95)
        mean = statistics.mean(values)
        print(f"{stage:<16}{p50:>9.2f}s{p95:>9.2f}s{mean:>9.2f}s")


if __name__ == "__main__":
    main()
