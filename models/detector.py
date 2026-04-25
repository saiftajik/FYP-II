import numpy as np
from PIL import Image
import io
import logging

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# CLASS LABELS — the ONLY place you need to edit when the class order is known.
# Match the order of the model's output neurons exactly.
#
# Examples:
#   CLASS_NAMES = ["Normal", "Pneumonia", "TB"]
#   CLASS_NAMES = ["Pneumonia", "TB", "Normal"]
# ─────────────────────────────────────────────────────────────────────────────
CLASS_NAMES = ["Class_0", "Class_1", "Class_2"]


def load_detector(weights_path: str):
    """Load Keras model from .h5 or .keras file. Returns None on failure."""
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(weights_path)
        logger.info("Detector model loaded from %s", weights_path)
        return model
    except FileNotFoundError:
        logger.warning("Detector weights not found at %s", weights_path)
        return None
    except Exception as exc:
        logger.error("Failed to load detector: %s", exc)
        return None


def preprocess_for_detector(image_bytes: bytes) -> np.ndarray:
    """
    Keras preprocessing pipeline:
      - Resize to 224×224
      - Convert to RGB
      - Normalize pixels to [0, 1]
      - Add batch dimension → shape (1, 224, 224, 3)
    """
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((224, 224))
    arr = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def detect_disease(model, image_bytes: bytes) -> dict:
    """
    Run the Keras detector on raw image bytes.

    Returns:
        {
            "prediction": str,          # class name with highest probability
            "probabilities": {str: float},
        }
    """
    tensor = preprocess_for_detector(image_bytes)
    raw_probs = model.predict(tensor, verbose=0)[0]

    # Guard: if model output length doesn't match CLASS_NAMES, pad/trim
    n = len(CLASS_NAMES)
    probs = list(raw_probs[:n]) if len(raw_probs) >= n else list(raw_probs) + [0.0] * (n - len(raw_probs))

    prob_map = {cls: float(p) for cls, p in zip(CLASS_NAMES, probs)}
    top_class = max(prob_map, key=prob_map.get)

    return {
        "prediction": top_class,
        "probabilities": prob_map,
    }
