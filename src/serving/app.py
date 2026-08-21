"""FastAPI service for the neuroscribe pipeline: segmentation -> extraction
-> finetuned-LLM report/QA generation. See src/serving/README.md for setup,
hardware requirements, and known limitations.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

import nibabel as nib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from src.generation.prompts import STYLES
from src.segmentation.inference import MODALITIES, save_mask
from src.serving import pipeline
from src.serving.model_loader import LoadedModel, load_model
from src.serving.schemas import (
    AnalyzeResponse,
    ExtractResponse,
    QARequest,
    QAResponse,
    ReportRequest,
    ReportResponse,
    SegmentResponse,
    StageTimings,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger("neuroscribe.serving")

_ALLOWED_MASK_SUFFIXES = (".nii", ".nii.gz")


class AppState:
    llm: LoadedModel | None = None
    llm_load_error: str | None = None
    llm_load_attempted: bool = False
    llm_lock: asyncio.Lock = asyncio.Lock()


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # LLM is loaded lazily on first /report, /qa, or /analyze call, not here —
    # /segment and /extract don't need it and shouldn't wait on (or be blocked
    # by the failure of) a multi-GB model load at startup. This also means a
    # fixed adapter path or newly-available GPU takes effect on the next
    # request without a restart, instead of being stuck at the startup
    # attempt's outcome for the service's whole lifetime.
    yield


app = FastAPI(title="neuroscribe serving", lifespan=lifespan)


async def _require_llm() -> LoadedModel:
    if state.llm is not None:
        return state.llm

    async with state.llm_lock:
        if state.llm is not None:  # another request may have loaded it while we waited for the lock
            return state.llm
        state.llm_load_attempted = True
        try:
            # blocking (model load / device probe) — off the event loop
            state.llm = await asyncio.to_thread(load_model)
            state.llm_load_error = None
            logger.info("LLM loaded lazily on first request")
        except Exception as e:  # noqa: BLE001 — see NO_GPU_MESSAGE / model_loader for the intent here
            state.llm_load_error = str(e)
            logger.error(f"LLM failed to load: {e}")
            raise HTTPException(status_code=503, detail=f"LLM not available on this machine: {e}") from e

    return state.llm


def _validate_style(style: str) -> None:
    if style not in STYLES:
        raise HTTPException(status_code=422, detail=f"style must be one of {list(STYLES)}, got '{style}'")


def _upload_suffix(filename: str) -> str:
    lower = filename.lower()
    for suf in _ALLOWED_MASK_SUFFIXES:
        if lower.endswith(suf):
            return suf
    raise HTTPException(status_code=400, detail=f"'{filename}' must be a .nii or .nii.gz file")


async def _save_upload(upload: UploadFile, dest_stem: Path) -> Path:
    """Save upload to dest_stem + the upload's actual extension (.nii or
    .nii.gz) — nibabel/MONAI infer file format from the extension, so it
    must match what was really uploaded, not be hardcoded to one or the
    other (BraTS2020 ships uncompressed .nii, but a real client could send
    either).
    """
    suffix = _upload_suffix(upload.filename)
    dest = dest_stem.with_name(dest_stem.name + suffix)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as f:
        shutil.copyfileobj(upload.file, f)
    return dest


def _log_request(endpoint: str, elapsed_s: float, **stage_times: float) -> None:
    stages = " ".join(f"{k}={v:.2f}s" for k, v in stage_times.items())
    logger.info(f"{endpoint} total={elapsed_s:.2f}s {stages}")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "llm_loaded": state.llm is not None,
        "llm_load_attempted": state.llm_load_attempted,
        "llm_device": state.llm.device if state.llm else None,
        "llm_degraded": state.llm.degraded if state.llm else None,
        "llm_error": state.llm_load_error,
    }


@app.post("/segment", response_model=SegmentResponse)
async def segment(
    patient_id: str = Form(...),
    t1: UploadFile = File(...),
    t1ce: UploadFile = File(...),
    t2: UploadFile = File(...),
    flair: UploadFile = File(...),
) -> SegmentResponse:
    t0 = time.time()
    uploads = {"t1": t1, "t1ce": t1ce, "t2": t2, "flair": flair}
    missing = [m for m in MODALITIES if m not in uploads]
    if missing:
        raise HTTPException(status_code=400, detail=f"missing required modalities: {missing}")

    with tempfile.TemporaryDirectory() as tmp:
        patient_dir = Path(tmp) / patient_id
        saved_paths = {}
        for mod, upload in uploads.items():
            saved_paths[mod] = await _save_upload(upload, patient_dir / f"{patient_id}_{mod}")

        try:
            mask, seg_time = pipeline.run_segment_stage(patient_dir)
        except FileNotFoundError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        ref_path = saved_paths["flair"]
        out_dir = Path(tempfile.gettempdir()) / "neuroscribe_masks"
        out_path = out_dir / f"{patient_id}_pred_seg.nii.gz"
        save_mask(mask, ref_path, out_path)

    mask_summary = {str(label): int(np.sum(mask == label)) for label in (0, 1, 2, 4)}
    elapsed = time.time() - t0
    _log_request("/segment", elapsed, segmentation=seg_time)

    return SegmentResponse(
        patient_id=patient_id,
        mask_summary=mask_summary,
        mask_shape=tuple(mask.shape),
        mask_path=str(out_path),
        processing_time_s=elapsed,
    )


@app.post("/extract", response_model=ExtractResponse)
async def extract(
    patient_id: str = Form(...),
    mask_file: UploadFile = File(...),
) -> ExtractResponse:
    t0 = time.time()
    _upload_suffix(mask_file.filename)  # raises 400 if not .nii/.nii.gz

    with tempfile.TemporaryDirectory() as tmp:
        mask_path = await _save_upload(mask_file, Path(tmp) / "mask")
        try:
            img = nib.load(str(mask_path))
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"could not load NIfTI file: {e}") from e
        mask = np.asarray(img.dataobj).astype(np.uint8)
        features, extract_time = pipeline.run_extract_stage(mask, img.affine, patient_id)

    elapsed = time.time() - t0
    _log_request("/extract", elapsed, extraction=extract_time)
    return ExtractResponse(features=features, processing_time_s=elapsed)


@app.post("/report", response_model=ReportResponse)
async def report(req: ReportRequest) -> ReportResponse:
    _validate_style(req.style)
    llm = await _require_llm()
    t0 = time.time()
    text, gen_time = pipeline.run_report_stage(llm, req.features, req.style)
    elapsed = time.time() - t0
    _log_request("/report", elapsed, generation=gen_time)
    return ReportResponse(report_text=text, style=req.style, processing_time_s=elapsed)


@app.post("/qa", response_model=QAResponse)
async def qa(req: QARequest) -> QAResponse:
    llm = await _require_llm()
    t0 = time.time()
    text, gen_time = pipeline.run_qa_stage(llm, req.features, req.question)
    elapsed = time.time() - t0
    _log_request("/qa", elapsed, generation=gen_time)
    return QAResponse(answer=text, processing_time_s=elapsed)


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(
    patient_id: str = Form(...),
    style: str = Form("concise_clinical_note"),
    t1: UploadFile = File(...),
    t1ce: UploadFile = File(...),
    t2: UploadFile = File(...),
    flair: UploadFile = File(...),
) -> AnalyzeResponse:
    _validate_style(style)
    llm = await _require_llm()
    t0 = time.time()

    uploads = {"t1": t1, "t1ce": t1ce, "t2": t2, "flair": flair}
    with tempfile.TemporaryDirectory() as tmp:
        patient_dir = Path(tmp) / patient_id
        saved_paths = {}
        for mod, upload in uploads.items():
            saved_paths[mod] = await _save_upload(upload, patient_dir / f"{patient_id}_{mod}")

        try:
            mask, seg_time = pipeline.run_segment_stage(patient_dir)
        except FileNotFoundError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        affine = nib.load(str(saved_paths["flair"])).affine
        features, extract_time = pipeline.run_extract_stage(mask, affine, patient_id)

    report_text, gen_time = pipeline.run_report_stage(llm, features, style)
    elapsed = time.time() - t0

    timings = StageTimings(
        segmentation_s=seg_time, extraction_s=extract_time, generation_s=gen_time, total_s=elapsed
    )
    _log_request("/analyze", elapsed, segmentation=seg_time, extraction=extract_time, generation=gen_time)

    return AnalyzeResponse(
        patient_id=patient_id, features=features, style=style, report_text=report_text, timings=timings
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
