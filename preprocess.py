"""
preprocess.py — Background Removal via U2-Net ONNX (no rembg, no pymatting)
=============================================================================
Runs background removal locally using the U2-Net ONNX model directly through
onnxruntime — no rembg, no pymatting, no numba. Fully compatible with Python 3.12.

The U2-Net model is downloaded once from GitHub on first use and cached at
~/.u2net/u2net.onnx. All subsequent runs are fully offline.

The alpha mask produced by U2-Net is composited onto a solid black RGB
background before saving. Black is chosen deliberately: MiDaS interprets
uniform low-texture regions as far away, producing a clean near-zero depth
signal that the edge-threshold filter in grid_mesh.py naturally discards.
"""

import io
import os
import urllib.request

import numpy as np
import onnxruntime as ort
from PIL import Image

# U2-Net ONNX model — downloaded once, cached locally
_MODEL_URL  = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx"
_MODEL_PATH = os.path.join(os.path.expanduser("~"), ".u2net", "u2net.onnx")
_INPUT_SIZE = (320, 320)

# Module-level session — loaded once, reused across calls
_session: ort.InferenceSession | None = None


def _get_session() -> ort.InferenceSession:
    global _session
    if _session is not None:
        return _session

    if not os.path.exists(_MODEL_PATH):
        os.makedirs(os.path.dirname(_MODEL_PATH), exist_ok=True)
        print(f"Downloading U2-Net model to {_MODEL_PATH} (one-time, ~170 MB)...", flush=True)
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        print("Model downloaded.", flush=True)

    _session = ort.InferenceSession(_MODEL_PATH, providers=["CPUExecutionProvider"])
    return _session


def _predict_mask(img_rgb: np.ndarray) -> np.ndarray:
    """
    Run U2-Net inference on an RGB image.
    Returns a float32 alpha mask in [0, 1] at the original image size.
    """
    h, w = img_rgb.shape[:2]

    # Preprocess: resize → normalize to [-1, 1] range U2-Net expects
    pil = Image.fromarray(img_rgb).resize(_INPUT_SIZE, Image.BILINEAR)
    inp = np.array(pil, dtype=np.float32) / 255.0
    inp = ((inp - np.array([0.485, 0.456, 0.406], dtype=np.float32))
           / np.array([0.229, 0.224, 0.225], dtype=np.float32))
    inp = inp.transpose(2, 0, 1)[np.newaxis].astype(np.float32)  # (1, 3, 320, 320)

    session = _get_session()
    input_name = session.get_inputs()[0].name
    output = session.run(None, {input_name: inp})[0]  # (1, 1, 320, 320)

    # Sigmoid + normalize to [0, 1]
    mask = 1.0 / (1.0 + np.exp(-output[0, 0]))
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)

    # Resize mask back to original image dimensions
    mask_pil = Image.fromarray((mask * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    return np.array(mask_pil, dtype=np.float32) / 255.0


def remove_background(input_path: str, output_path: str) -> str:
    """
    Remove the background from an image and composite onto solid black.

    Parameters
    ----------
    input_path  : path to the source image (any format PIL can read)
    output_path : path where the result PNG will be saved

    Returns
    -------
    output_path (str) — same value passed in, for convenient chaining
    """
    print("Removing background...", flush=True)

    img = Image.open(input_path).convert("RGB")
    img_rgb = np.array(img, dtype=np.uint8)

    mask = _predict_mask(img_rgb)                     # float32 [0,1], shape (H, W)

    # Composite: result = fg * mask + black * (1 - mask)
    mask3 = mask[:, :, np.newaxis]                    # (H, W, 1) for broadcasting
    composited = (img_rgb.astype(np.float32) * mask3).clip(0, 255).astype(np.uint8)

    Image.fromarray(composited).save(output_path)
    print(f"Background removed, saved to {output_path}", flush=True)
    return output_path
