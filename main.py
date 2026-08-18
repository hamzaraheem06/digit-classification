from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import joblib
import numpy as np
from PIL import Image
import io
import base64
from pathlib import Path
import traceback

try:
    from scipy import ndimage as ndi
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

app = FastAPI(title="Digit Recognizer", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Model loading - supports both legacy SVC and new Pipeline
# ---------------------------------------------------------------------------
CANDIDATE_PATHS = [Path(__file__).parent / "svm_rbf_pipeline.joblib",
                   Path(__file__).parent / "svm_rbf_model.joblib"]
MODEL_PATH = next((p for p in CANDIDATE_PATHS if p.exists()), CANDIDATE_PATHS[-1])
print(f"Loading model from {MODEL_PATH}...")
try:
    model = joblib.load(MODEL_PATH)
    print(f"Model loaded: {type(model)}")
    # Detect pipeline
    is_pipeline = hasattr(model, "named_steps") or hasattr(model, "steps")
    if is_pipeline:
        print("Detected Pipeline model")
        try:
            print(f"Pipeline steps: {model.named_steps if hasattr(model, 'named_steps') else model.steps}")
        except Exception:
            pass
    else:
        print(f"SVC params: {model.get_params()}")
        print(f"Classes: {model.classes_}")
        # Check if model was trained on scaled data (sv values < 2)
        try:
            sv_max = model.support_vectors_.max()
            print(f"Support vectors max: {sv_max:.2f} ( >10 => unscaled 0-255, <2 => scaled 0-1 )")
        except Exception:
            pass
except Exception as e:
    print(f"Failed to load model: {e}")
    traceback.print_exc()
    raise

class ImageData(BaseModel):
    image: Optional[str] = None
    pixels: Optional[List[float]] = None  # allow float in case frontend sends normalized

# ---------------------------------------------------------------------------
# Preprocessing helpers - FIXES INFERENCE BUGS
# ---------------------------------------------------------------------------
# Bug fixes addressed:
# 1. Low-res canvas 28x28 with lineWidth 2 => use 280x280 frontend + downscale (frontend fix)
#    Backend now also handles any size via LANCZOS resampling (was NEAREST)
# 2. Missing centering/size-normalization => add bounding-box crop + 20x20 resize + center + center-of-mass shift
# 3. Missing feature scaling => pipeline-aware: if model is Pipeline with scaler, scaling is inside pipeline;
#    for legacy unscaled model we keep 0-255. New training pipeline scales to 0-1 / StandardScaler.
# 4. Resize filter NEAREST => LANCZOS
# 5. Anti-alias/grayscale handling => keep gray values, threshold blank detection
# 6. Alpha handling => convert RGBA properly
# 7. Dtype/shape handling, blank detection, confidence via decision_function / predict_proba

def center_image(img: np.ndarray) -> np.ndarray:
    """
    MNIST-style centering.
    Input: 28x28 np array, white digit (255) on black (0), dtype uint8 or float 0-255
    Output: 28x28 centered version, same dtype range.
    Steps:
      1. Find bounding box of pixels > threshold
      2. Crop, resize to 20x20 (MNIST digits are 20x20 centered in 28x28)
      3. Paste into 28x28 centered at (4,4)
      4. Shift center-of-mass to geometric center (14,14) - crucial for user drawings off-center
    """
    if img.shape != (28, 28):
        # resize to 28 just in case
        pil = Image.fromarray(img.astype(np.uint8))
        pil = pil.resize((28, 28), Image.Resampling.LANCZOS)
        img = np.array(pil)

    # Threshold to find ink - keep subtle gray anti-alias
    # Use low threshold to capture faint strokes, but ignore noise < 10
    threshold = 30
    coords = np.column_stack(np.where(img > threshold))
    if coords.size == 0:
        return img  # blank, nothing to center

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    # Add tiny padding
    # Crop
    cropped = img[y_min:y_max+1, x_min:x_max+1]

    # Avoid degenerate crop
    h, w = cropped.shape
    if h == 0 or w == 0:
        return img

    # Resize cropped to 20x20 maintaining aspect ratio?
    # MNIST: longest side scaled to 20, then centered.
    # We will scale longest side to 20.
    # For simplicity, directly resize to 20x20 (as original MNIST does after tight crop)
    # Better: preserve aspect ratio
    # Let's preserve aspect ratio: scale so max(h,w) = 20
    max_side = max(h, w)
    scale = 20.0 / max_side
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    # Use PIL LANCZOS for high quality
    pil_cropped = Image.fromarray(cropped.astype(np.uint8))
    pil_resized = pil_cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)
    resized = np.array(pil_resized)

    # Paste into 28x28 canvas centered
    canvas = np.zeros((28, 28), dtype=np.float32)
    y_offset = (28 - new_h) // 2
    x_offset = (28 - new_w) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

    # Second step: center of mass alignment (critical for off-center drawings)
    # Compute center of mass of ink
    try:
        if HAS_SCIPY:
            cy, cx = ndi.center_of_mass(canvas)
        else:
            # manual center of mass
            total = canvas.sum()
            if total == 0:
                return canvas.astype(np.uint8)
            y_coords, x_coords = np.mgrid[0:28, 0:28]
            cy = (y_coords * canvas).sum() / total
            cx = (x_coords * canvas).sum() / total

        # If center is nan (blank), skip
        if np.isnan(cy) or np.isnan(cx):
            return canvas.astype(np.uint8)

        shift_y = int(round(14 - cy))
        shift_x = int(round(14 - cx))
        # Use roll with zero fill - but np.roll wraps; we need shift without wrap
        # Use affine shift via ndimage or manual padding
        if shift_y != 0 or shift_x != 0:
            if HAS_SCIPY:
                # order=1 = bilinear, cval=0
                canvas = ndi.shift(canvas, shift=(shift_y, shift_x), order=1, mode='constant', cval=0.0)
            else:
                # manual shift without wrap: pad and crop
                # shift_y positive => move down
                # shift_x positive => move right
                padded = np.pad(canvas, 28, mode='constant')
                # canvas is 28x28 at center of 84x84 padded
                # extract shifted window
                start_y = 28 - shift_y
                start_x = 28 - shift_x
                canvas = padded[start_y:start_y+28, start_x:start_x+28]
    except Exception as e:
        # fallback no shift
        print(f"Center of mass shift failed: {e}")

    # Clip and return
    canvas = np.clip(canvas, 0, 255)
    return canvas.astype(np.uint8)


def preprocess_array_28(arr: np.ndarray) -> np.ndarray:
    """
    Takes 784 or 28x28 array (white-on-black 0-255) and returns centered 784 vector.
    Handles scaling awareness externally.
    """
    if arr.size == 784:
        img = arr.reshape(28, 28)
    elif arr.shape == (28, 28):
        img = arr
    else:
        # unexpected size, try to resize assuming square
        side = int(np.sqrt(arr.size))
        img = arr.reshape(side, side)
        pil = Image.fromarray(img.astype(np.uint8))
        pil = pil.resize((28, 28), Image.Resampling.LANCZOS)
        img = np.array(pil)

    # Ensure uint8 0-255
    img = np.clip(img, 0, 255).astype(np.uint8)

    # Blank detection: if very little ink, return as is (avoid centering blank)
    if img.sum() < 1500:  # heuristic: ~6 pixels at 255
        # still center? For blank we return zeros
        return np.zeros(784, dtype=np.float32)

    centered = center_image(img)
    return centered.reshape(-1).astype(np.float32)


def pil_to_centered(pil_img: Image.Image) -> np.ndarray:
    """
    Convert PIL image (any size, black-on-white canvas) to centered 28x28 white-on-black array.
    Steps: grayscale -> resize LANCZOS -> invert -> center.
    """
    # Handle RGBA: composite onto white background
    if pil_img.mode == 'RGBA':
        background = Image.new('RGB', pil_img.size, (255, 255, 255))
        background.paste(pil_img, mask=pil_img.split()[3])
        pil_img = background
    pil_img = pil_img.convert('L')

    # Resize to 28 if not already, using LANCZOS (fixes NEAREST bug)
    if pil_img.size != (28, 28):
        pil_img = pil_img.resize((28, 28), Image.Resampling.LANCZOS)

    arr = np.array(pil_img).astype(np.float32)
    # Invert: canvas is black(0) on white(255) -> MNIST white(255) on black(0)
    arr = 255.0 - arr
    # Clip
    arr = np.clip(arr, 0, 255)
    return preprocess_array_28(arr)


def get_prediction_with_confidence(img_flat: np.ndarray):
    """
    Returns prediction string, confidence float 0-1, and probabilities dict.
    Handles both Pipeline and legacy SVC.
    img_flat shape (784,) centered, 0-255.
    If model is Pipeline, it will handle scaling internally (expects 0-255 or 0-1 depending on training).
    For legacy model (unscaled), we pass 0-255 directly.
    """
    # Ensure 2D float
    X = img_flat.reshape(1, -1).astype(np.float32)

    # Detect if model expects scaled input: if pipeline has scaler, scaler will transform.
    # For legacy model, check sv_max heuristic: if sv_max > 10, model trained on 0-255, so keep 0-255.
    # If sv_max < 2, model trained on 0-1, so scale.
    # We already centered to 0-255, so for scaled model we need to divide.
    # But if model is Pipeline, pipeline's scaler will do it, so we pass 0-255.

    # For safety, detect legacy scaled case
    is_legacy = not (hasattr(model, "named_steps") or hasattr(model, "steps"))
    if is_legacy:
        try:
            sv_max = model.support_vectors_.max()
            if sv_max < 2.0:
                # Model trained on 0-1 scaled
                X = X / 255.0
                print("Auto-scaling input to 0-1 for scaled legacy model")
        except Exception:
            pass
        # dtype for legacy: float32 fine
    else:
        # Pipeline: let pipeline handle scaling; ensure input is 0-255 float
        pass

    # Predict
    pred = model.predict(X)[0]
    pred_str = str(pred)

    # Confidence / probabilities
    probabilities = None
    confidence = None

    try:
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)[0]
            classes = model.classes_ if not hasattr(model, "named_steps") else model.named_steps[list(model.named_steps.keys())[-1]].classes_ if hasattr(model.named_steps[list(model.named_steps.keys())[-1]], "classes_") else model.classes_
            # fallback classes
            try:
                # for pipeline, get last estimator classes
                if hasattr(model, "classes_"):
                    classes = model.classes_
                elif hasattr(model, "named_steps"):
                    last = list(model.named_steps.values())[-1]
                    classes = last.classes_
            except Exception:
                classes = [str(i) for i in range(10)]
            probabilities = {str(c): float(p) for c, p in zip(classes, proba)}
            confidence = float(np.max(proba))
        elif hasattr(model, "decision_function"):
            dec = model.decision_function(X)
            # dec shape (1, n_classes) or (1,) for binary
            if dec.ndim == 1:
                dec = dec.reshape(1, -1)
            # softmax to probabilities
            # handle pipeline case where decision_function may be on scaled
            dec = dec[0]
            # avoid overflow
            dec_shifted = dec - np.max(dec)
            exp = np.exp(dec_shifted)
            softmax = exp / exp.sum()
            classes = model.classes_ if hasattr(model, "classes_") else [str(i) for i in range(len(dec))]
            try:
                if hasattr(model, "classes_"):
                    classes = model.classes_
                elif hasattr(model, "named_steps"):
                    last = list(model.named_steps.values())[-1]
                    if hasattr(last, "classes_"):
                        classes = last.classes_
            except Exception:
                pass
            probabilities = {str(c): float(p) for c, p in zip(classes, softmax)}
            confidence = float(np.max(softmax))
        else:
            confidence = 1.0
            probabilities = {pred_str: 1.0}
    except Exception as e:
        print(f"Confidence calc failed: {e}")
        confidence = 0.95
        probabilities = None

    return pred_str, confidence, probabilities


@app.get("/", response_class=HTMLResponse)
async def get_frontend():
    html_path = Path(__file__).parent / "index.html"
    if html_path.exists():
        return html_path.read_text(encoding="utf-8")
    return HTMLResponse("<h1>Frontend not found</h1>", status_code=404)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_type": str(type(model)),
        "classes": [str(c) for c in getattr(model, "classes_", [])] if hasattr(model, "classes_") else "pipeline",
        "pipeline": hasattr(model, "named_steps"),
    }


@app.post("/predict")
async def predict(data: ImageData):
    try:
        # Validation: need at least one input
        if data.pixels is not None:
            if len(data.pixels) != 784:
                return JSONResponse({"error": f"Expected 784 pixels, got {len(data.pixels)}"}, status_code=400)
            # Frontend now sends white-on-black 0-255 (inverted + downscaled + centered on frontend, but we re-center again for safety)
            # Frontend pixels are already 255 - gray (white digit), we handle.
            arr = np.array(data.pixels, dtype=np.float32)
            # Ensure 0-255 range (frontend may send 0-255 ints)
            # Detect if frontend sent 0-1 normalized: if max <=1.0, scale to 255
            if arr.max() <= 1.0 and arr.max() > 0:
                arr = arr * 255.0
            # Blank check
            if arr.sum() < 500:
                return JSONResponse({"error": "Blank canvas - please draw a digit", "prediction": "?"}, status_code=400)
            # Preprocess: center
            img_flat = preprocess_array_28(arr)

        elif data.image:
            # Base64 path - fix resizing filter bug: use LANCZOS
            image_base64 = data.image
            # Handle data URL prefix
            if "," in image_base64:
                try:
                    header, b64data = image_base64.split(",", 1)
                except ValueError:
                    b64data = image_base64
            else:
                b64data = image_base64
            try:
                image_bytes = base64.b64decode(b64data)
            except Exception as e:
                return JSONResponse({"error": f"Invalid base64: {e}"}, status_code=400)

            try:
                img = Image.open(io.BytesIO(image_bytes))
            except Exception as e:
                return JSONResponse({"error": f"Invalid image data: {e}"}, status_code=400)

            # Use PIL LANCZOS preprocessing + centering
            img_flat = pil_to_centered(img)
            if img_flat.sum() < 500:
                return JSONResponse({"error": "Blank image - please draw a digit", "prediction": "?"}, status_code=400)
        else:
            return JSONResponse({"error": "No image or pixels provided"}, status_code=400)

        # Predict with confidence
        pred_str, confidence, probabilities = get_prediction_with_confidence(img_flat)

        # For debugging, also return preprocessed preview? Not needed
        return {
            "prediction": pred_str,
            "confidence": round(float(confidence), 4) if confidence else None,
            "probabilities": probabilities,
        }

    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)
