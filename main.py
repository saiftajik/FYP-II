import logging
import os
from datetime import datetime
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from models.validator import load_validator, validate_xray
from models.detector import CLASS_NAMES, detect_disease, load_detector

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("xray-app")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
VALIDATOR_PATH = os.path.join(BASE_DIR, "weights", "xray_validator.pth")
DETECTOR_PATH  = os.path.join(BASE_DIR, "weights", "tb_pneumonia.keras")
STATIC_DIR     = os.path.join(BASE_DIR, "static")

# ── Global model handles ──────────────────────────────────────────────────────
device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
validator_model = None
detector_model  = None


# ── Lifespan (replaces on_event startup/shutdown) ─────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global validator_model, detector_model

    logger.info("Using device: %s", device)

    # --- Load validator ---
    validator_model = load_validator(VALIDATOR_PATH, device)
    if validator_model is None:
        logger.warning(
            "Validator weights missing at '%s'. Place xray_validator.pth in weights/", VALIDATOR_PATH
        )
    else:
        logger.info("✓ Validator ready")

    # --- Load detector ---
    detector_model = load_detector(DETECTOR_PATH)
    if detector_model is None:
        logger.warning(
            "Detector weights missing at '%s'. Place tb_pneumonia.h5 in weights/", DETECTOR_PATH
        )
    else:
        logger.info("✓ Detector ready  |  classes: %s", CLASS_NAMES)

    yield  # app runs here

    logger.info("Shutting down — releasing models")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="X-Ray Diagnostic AI",
    description="Pneumonia & Tuberculosis detection from chest X-rays",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def serve_index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "validator_loaded": validator_model is not None,
        "detector_loaded":  detector_model is not None,
        "class_names":      CLASS_NAMES,
        "device":           str(device),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    timestamp = datetime.utcnow().isoformat()
    filename  = file.filename or "unknown"

    # ── Guard: model availability ─────────────────────────────────────────────
    if validator_model is None or detector_model is None:
        missing = []
        if validator_model is None: missing.append("validator")
        if detector_model  is None: missing.append("detector")
        logger.error("[%s] %s | models not loaded: %s", timestamp, filename, missing)
        raise HTTPException(
            status_code=503,
            detail={"error": f"Model(s) not loaded: {', '.join(missing)}. "
                             "Place weight files in the weights/ directory and restart."},
        )

    # ── Read image bytes ──────────────────────────────────────────────────────
    try:
        image_bytes = await file.read()
        if not image_bytes:
            raise ValueError("Empty file")
    except Exception as exc:
        logger.warning("[%s] %s | failed to read file: %s", timestamp, filename, exc)
        raise HTTPException(status_code=400, detail={"error": f"Could not read image file: {exc}"})

    # ── Step 1 — Validator ────────────────────────────────────────────────────
    try:
        val_result = validate_xray(validator_model, image_bytes, device)
    except Exception as exc:
        logger.error("[%s] %s | validator error: %s", timestamp, filename, exc)
        raise HTTPException(status_code=500, detail={"error": f"Validator error: {exc}"})

    logger.info(
        "[%s] %s | validator → is_xray=%s  conf=%.3f",
        timestamp, filename, val_result["is_valid_xray"], val_result["confidence"],
    )

    if not val_result["is_valid_xray"]:
        return {
            "is_valid_xray":       False,
            "validator_confidence": val_result["confidence"],
            "prediction":          None,
            "probabilities":       {},
            "error":               "Not a chest X-ray",
        }

    # ── Step 2 — Detector ─────────────────────────────────────────────────────
    try:
        det_result = detect_disease(detector_model, image_bytes)
    except Exception as exc:
        logger.error("[%s] %s | detector error: %s", timestamp, filename, exc)
        raise HTTPException(status_code=500, detail={"error": f"Detector error: {exc}"})

    logger.info(
        "[%s] %s | detector → prediction=%s  probs=%s",
        timestamp, filename, det_result["prediction"],
        {k: f"{v:.3f}" for k, v in det_result["probabilities"].items()},
    )

    return {
        "is_valid_xray":       True,
        "validator_confidence": val_result["confidence"],
        "prediction":          det_result["prediction"],
        "probabilities":       det_result["probabilities"],
        "error":               None,
    }
