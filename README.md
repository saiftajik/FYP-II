# X-Ray Diagnostic AI

Chest X-ray validation and disease detection (Pneumonia / TB) powered by two
independent AI models — a PyTorch validator and a Keras/TensorFlow detector.

---

## Quick-Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> GPU-accelerated PyTorch is optional. The app falls back to CPU automatically.

---

### 2. Place model weights

```
xray-app/
└── weights/
    ├── xray_validator.pth      ← PyTorch MobileNetV2 validator
    └── tb_pneumonia.keras      ← Keras TB/Pneumonia detector
```

The server starts without weights but returns **HTTP 503** on any `/predict`
call until both files are present and the server is restarted.

---

### 3. Run the server

```bash
cd xray-app
uvicorn main:app --reload
```

Then open **http://localhost:8000** in your browser.

---

## Changing the Class Labels

> **This is the only change needed when you know the model's output order.**

Open **`models/detector.py`** and edit the top-level list:

```python
# models/detector.py  (line 1 of the constant block)
CLASS_NAMES = ["Normal", "Pneumonia", "TB"]
```

Match the order to your model's output neurons. The frontend colors update
automatically — "Normal" → green, "Pneumonia" → orange, "TB" → red.

---

## Using a `.keras` Model Instead of `.h5`

In **`main.py`** change the detector path:

```python
DETECTOR_PATH = os.path.join(BASE_DIR, "weights", "tb_pneumonia.keras")
```

`tf.keras.models.load_model` handles both formats transparently.

---

## API Reference

### `GET /health`

```json
{
  "status": "ok",
  "validator_loaded": true,
  "detector_loaded": true,
  "class_names": ["Normal", "Pneumonia", "TB"],
  "device": "cpu"
}
```

### `POST /predict`

**Request:** `multipart/form-data` with field `file` (JPG / PNG image)

**Response (invalid X-ray):**
```json
{
  "is_valid_xray": false,
  "validator_confidence": 0.42,
  "prediction": null,
  "probabilities": {},
  "error": "Not a chest X-ray"
}
```

**Response (valid X-ray):**
```json
{
  "is_valid_xray": true,
  "validator_confidence": 0.97,
  "prediction": "Pneumonia",
  "probabilities": {
    "Normal": 0.03,
    "Pneumonia": 0.91,
    "TB": 0.06
  },
  "error": null
}
```

**Error codes:**

| Code | Meaning |
|------|---------|
| 400  | Image file could not be read |
| 503  | One or both models not loaded |
| 500  | Unexpected server error |

---

## Project Structure

```
xray-app/
├── main.py              ← FastAPI app, startup, endpoints
├── models/
│   ├── __init__.py
│   ├── validator.py     ← PyTorch MobileNetV2 loader + inference
│   └── detector.py      ← Keras model loader + inference + CLASS_NAMES
├── weights/
│   ├── xray_validator.pth
│   └── tb_pneumonia.h5
├── static/
│   └── index.html       ← Single-page UI (Tailwind CSS + Vanilla JS)
└── requirements.txt
```

---

## Notes

- The validator uses a **0.80 confidence threshold** for accepting an image as a
  valid X-ray. Adjust `CONFIDENCE_THRESHOLD` in `models/validator.py` if needed.
- All prediction requests are logged with timestamp, filename, and result.
- CORS is open (`*`) for development. Restrict origins in production.
