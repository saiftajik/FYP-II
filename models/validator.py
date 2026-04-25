import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io
import logging

logger = logging.getLogger(__name__)

VALIDATOR_CLASSES = ['not_xray', 'xray']
CONFIDENCE_THRESHOLD = 0.80

# ImageNet normalization stats
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Lambda(lambda img: img.convert("RGB")),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def build_validator_model() -> nn.Module:
    """Build MobileNetV2 with custom classifier head."""
    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(1280, 128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, 2),
    )
    return model


def load_validator(weights_path: str, device: torch.device) -> nn.Module | None:
    """
    Load validator weights from disk using multiple strategies. Returns None on failure.

    Strategy 1 — full model object saved with torch.save(model, ...)
    Strategy 2 — state_dict saved with torch.save(model.state_dict(), ...)
    Strategy 3 — checkpoint dict with a 'state_dict' key
    Strategy 4 — strict=False fallback (partial / mismatched keys)
    """
    try:
        payload = torch.load(weights_path, map_location=device, weights_only=False)
    except FileNotFoundError:
        logger.warning("Validator weights not found at '%s'", weights_path)
        return None
    except Exception as exc:
        logger.error("Failed to read weights file: %s", exc)
        return None

    # ── Strategy 1: file IS already a full nn.Module ──────────────────────
    if isinstance(payload, nn.Module):
        payload.to(device).eval()
        logger.info("Validator loaded as full model object")
        return payload

    # ── Strategies 2-4: file is a state_dict / checkpoint ────────────────
    model = build_validator_model()

    # Unwrap checkpoint dicts (e.g. {'state_dict': ..., 'epoch': ...})
    if isinstance(payload, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in payload:
                logger.info("Unwrapping checkpoint key '%s'", key)
                payload = payload[key]
                break

    # Strategy 2/3: strict load
    try:
        model.load_state_dict(payload, strict=True)
        model.to(device).eval()
        logger.info("Validator loaded via strict state_dict")
        return model
    except RuntimeError as strict_err:
        logger.warning("Strict load failed (%s) — retrying with strict=False", strict_err)

    # Strategy 4: non-strict load (ignores missing / unexpected keys)
    try:
        missing, unexpected = model.load_state_dict(payload, strict=False)
        if missing:
            logger.warning("Missing keys (set to random init): %s", missing)
        if unexpected:
            logger.warning("Unexpected keys (ignored): %s", unexpected)
        model.to(device).eval()
        logger.info("Validator loaded via non-strict state_dict")
        return model
    except Exception as exc:
        logger.error("Failed to load validator: %s", exc)
        return None


def validate_xray(model: nn.Module, image_bytes: bytes, device: torch.device) -> dict:
    """
    Run the validator on raw image bytes.

    Returns:
        {
            "is_valid_xray": bool,
            "confidence": float,   # confidence in the 'xray' class
        }
    """
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]

    xray_idx = VALIDATOR_CLASSES.index('xray')
    xray_conf = float(probs[xray_idx])
    is_valid = xray_conf >= CONFIDENCE_THRESHOLD

    return {
        "is_valid_xray": is_valid,
        "confidence": xray_conf,
    }
