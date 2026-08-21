# src/serving/

FastAPI service for the full neuroscribe pipeline: segmentation (MONAI) →
extraction (structured tumor features) → report/QA generation (finetuned
`google/gemma-4-E4B-it` + QLoRA adapter).

## How the LLM is loaded

**Base model + LoRA adapter (via `peft`), not a merged checkpoint.** Phase 6
(`notebooks/train_qlora.ipynb`) only ever saved the adapter via
`model.save_pretrained()` — there's no merged full-weights export anywhere in
this project. Producing one would mean loading the full-precision base model
once just to merge and re-save a second multi-GB copy, for no serving
benefit over `PeftModel.from_pretrained(base, adapter_path)` at request
time. So base+adapter is simply what we actually have, and what this loads.

## Running it

```bash
pip install -e ".[serving,segmentation]"

# download the adapter from Drive (MyDrive/neuroscribe/qlora_run/final_adapter/)
# to models/qlora_adapter/, or set SERVING_ADAPTER_PATH to point elsewhere

# make sure the MONAI segmentation bundle is present too:
python -m src.segmentation.download_bundle

uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
```

The LLM loads **lazily**, on the first `/report`, `/qa`, or `/analyze`
call — not at startup. The server comes up immediately regardless of
whether the adapter/GPU is available (verified: `/health` responds in
under 4s on this machine even with no adapter present). `/segment` and
`/extract` are usable right away since they never touch the LLM.
`GET /health` reports `llm_loaded` / `llm_load_attempted` / `llm_error` so
you can tell "hasn't tried yet" from "tried and failed" without making a
generation request. A load failure (or fix) takes effect on the next
request, not just at boot — no restart needed if you fix the adapter path
or attach a GPU mid-session.

## Hardware requirements

**No dedicated GPU is guaranteed outside Colab, so this fails loudly and
specifically rather than silently degrading:**

- **CUDA GPU**: the real, supported path. 4-bit quantized load
  (`bitsandbytes`), reasonable latency.
- **Apple Silicon (MPS)**: attempted in bf16, unquantized (bitsandbytes 4-bit
  doesn't support MPS) — logged as a loud "degraded fallback" warning at
  load time. Expect high memory use and slow generation; this is not a
  supported serving target, just something that happens to run.
- **Plain CPU, no GPU at all**: the service refuses to load the LLM and
  raises a clear `RuntimeError` on the first LLM-dependent request, pointing
  back to this section, rather than attempting generation that would take
  minutes per request. **`/segment` and `/extract` still work in this
  case** — they don't need the LLM, and MONAI segmentation runs fine on CPU
  or MPS (verified earlier in this project, ~8s/patient on MPS).

### Running on a GPU box

If you don't have a CUDA machine locally: provision a cloud GPU instance
(a T4 is enough — same tier used for training), clone the repo, install with
`pip install -e ".[serving,segmentation]"` plus `torch` with CUDA support,
download the adapter + segmentation bundle as above, then run the same
`uvicorn` command. No other changes needed — `model_loader.py` detects CUDA
automatically and takes the quantized path.

## Endpoints

| Endpoint | Input | Output |
|---|---|---|
| `POST /segment` | 4 NIfTI uploads (t1, t1ce, t2, flair) + patient_id | predicted mask summary (voxel counts, shape, saved path) |
| `POST /extract` | a segmentation mask upload + patient_id | `TumorFeatures` JSON |
| `POST /report` | `TumorFeatures` JSON + style | generated report text |
| `POST /qa` | `TumorFeatures` JSON + question | grounded answer |
| `POST /analyze` | 4 NIfTI uploads + patient_id + style | full chain: report + features + per-stage timings |
| `GET /health` | — | LLM load status |

`/report`, `/qa`, `/analyze` return `503` with the load-failure reason if the
LLM isn't available on this machine (see above) — checked per-request, not
just at startup, so the error message stays current.

## Benchmarking

```bash
python scripts/benchmark_serving.py --url http://localhost:8000
```

Runs `/analyze` against 5 real test-set patients, reports p50/p95 latency
per stage (segmentation, extraction, generation, total). Needs the LLM
loaded — bails with a clear message if it isn't.

## Known limitations

- **Single-request processing, no batching** — one request is handled at a
  time as far as the model is concerned; concurrent requests will queue on
  GPU access, not run in parallel.
- **Not production-hardened** — no auth, no rate limiting, no request
  queueing beyond what FastAPI/uvicorn give you by default, no persistent
  job tracking for long-running requests.
- **Temp files for uploads** — NIfTI uploads are written to a temp directory
  per request and cleaned up after; nothing is retained beyond the saved
  predicted mask (which currently accumulates in the OS temp dir — not
  garbage-collected).
- **`/analyze` always uses the last-uploaded style's prompt** — no
  multi-style generation in one call; call `/report` again with a different
  style against the same `/extract` output if you want more than one.

## Next step for true production deployment

This is plain `transformers` + `peft`, chosen deliberately to get something
working first rather than spending the remaining time on infra. For real
production serving, the next step would be **vLLM + Docker**:
- vLLM for continuous batching, PagedAttention, and much better GPU
  utilization under concurrent load (this service has none of that — see
  limitations above)
- Docker for a reproducible deployment artifact instead of a manually
  provisioned GPU box

`pyproject.toml` has a separate `serving-vllm` extra (`vllm>=0.4`, not
installed by default) as a placeholder for this — not wired into `app.py`
yet.
