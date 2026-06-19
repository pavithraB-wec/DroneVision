"""
Open-Vocabulary Detector — NVIDIA LocateAnything-3B
=======================================================
This module adds detection for CUSTOM objects that the trained YOLOv8
model (utils/detector.py) was never taught — e.g. "the man in the red
shirt", "solar panel", "boat", "fire hydrant" — just by typing a
description. YOLOv8 remains the default/primary engine for the 8 trained
drone classes (tree, building, vehicle, water_body, road, crop, house,
electric_pole); this module is only invoked when the user supplies a
custom object query on the upload form.

IMPORTANT LICENSING NOTE
-------------------------
NVIDIA LocateAnything-3B is released for RESEARCH / LEARNING use only.
NVIDIA's license does NOT permit commercial use. Keep this module
clearly labeled as experimental/research in the UI, and swap it for a
commercially-licensed open-vocabulary model (e.g. OWL-ViT under Apache
2.0, or a fine-tuned YOLO-World build) before any commercial deployment.

TWO BACKENDS (auto-selected, in this order)
---------------------------------------------
1. LOCAL  — runs the model on your own NVIDIA GPU via `transformers`.
   First run downloads ~8 GB of weights. Fast after that, no internet
   dependency, but only works on a machine with a CUDA-capable GPU.

2. HF SPACE (remote API) — calls NVIDIA's hosted Hugging Face Space
   (huggingface.co/spaces/nvidia/LocateAnything) over HTTP using
   gradio_client. No GPU or local install needed, but depends on the
   public Space being online and can be slower / rate-limited.

If neither backend is available (no GPU AND no internet/gradio_client),
detect() raises a clear RuntimeError that the Flask route catches and
turns into a friendly flash message — it never crashes the app.
"""

import os
import re
import json

# --- Backend availability checks (done lazily, not at import time) -------
_LOCAL_AVAILABLE = None   # cached True/False after first check
_REMOTE_AVAILABLE = None  # cached True/False after first check

_local_pipe = None  # cached HF transformers pipeline (loaded once)


def _check_local_backend():
    """
    Returns True if we can run LocateAnything-3B locally:
    - transformers + torch installed
    - an NVIDIA GPU (CUDA) is visible
    """
    global _LOCAL_AVAILABLE
    if _LOCAL_AVAILABLE is not None:
        return _LOCAL_AVAILABLE

    try:
        import torch
        _LOCAL_AVAILABLE = torch.cuda.is_available()
    except ImportError:
        _LOCAL_AVAILABLE = False

    return _LOCAL_AVAILABLE


def _check_remote_backend():
    """
    Returns True if we can reach NVIDIA's hosted Hugging Face Space
    via the gradio_client library. This is just a library-presence
    check — actual network reachability is only confirmed when a
    real call is made (and handled with a try/except there).
    """
    global _REMOTE_AVAILABLE
    if _REMOTE_AVAILABLE is not None:
        return _REMOTE_AVAILABLE

    try:
        import gradio_client  # noqa: F401
        _REMOTE_AVAILABLE = True
    except ImportError:
        _REMOTE_AVAILABLE = False

    return _REMOTE_AVAILABLE


def get_backend_status():
    """
    Used by the Flask app to show the user which backend is active,
    or whether the custom-object feature is unavailable entirely.

    Returns one of: 'local', 'remote', 'unavailable'
    """
    if _check_local_backend():
        return 'local'
    if _check_remote_backend():
        return 'remote'
    return 'unavailable'


# ---------------------------------------------------------------------
# LOCAL BACKEND — runs on your own NVIDIA GPU
# ---------------------------------------------------------------------
def _load_local_pipeline():
    """
    Loads (and caches) the LocateAnything-3B pipeline via transformers.
    Only called the first time a local detection is requested, so the
    ~8 GB download/load doesn't happen at Flask startup.
    """
    global _local_pipe
    if _local_pipe is not None:
        return _local_pipe

    from transformers import pipeline

    _local_pipe = pipeline(
        "image-text-to-text",
        model="nvidia/LocateAnything-3B",
        trust_remote_code=True,
    )
    return _local_pipe


def _detect_local(image_path, query):
    """
    Run LocateAnything-3B locally on an NVIDIA GPU.

    Args:
        image_path (str): path to image on disk
        query (str): plain-English object description, e.g. "red car"

    Returns:
        list[dict]: [{'label': str, 'confidence': float|None, 'bbox': [x1,y1,x2,y2]}]
                    bbox is in PIXEL coordinates (already converted from
                    the model's native 0-1000 scale)
    """
    from PIL import Image as PILImage

    pipe = _load_local_pipeline()

    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "url": image_path},
            {"type": "text", "text": f"Locate all the instances that match: {query}."},
        ],
    }]

    raw_result = pipe(text=messages)

    # Image dimensions needed to convert the model's 0-1000 scale to pixels
    with PILImage.open(image_path) as im:
        width, height = im.size

    return _parse_locateanything_output(raw_result, width, height, query)


# ---------------------------------------------------------------------
# REMOTE BACKEND — calls NVIDIA's hosted Hugging Face Space
# ---------------------------------------------------------------------
def _detect_remote(image_path, query):
    """
    Run LocateAnything-3B via NVIDIA's public Hugging Face Space demo,
    over HTTP. Requires no GPU and no local model download.

    Args:
        image_path (str): path to image on disk
        query (str): plain-English object description

    Returns:
        list[dict]: same shape as _detect_local()
    """
    from gradio_client import Client, handle_file
    from PIL import Image as PILImage

    client = Client("nvidia/LocateAnything")

    # NOTE: the exact API signature of a Hugging Face Space can change
    # over time (NVIDIA controls it, not us). If this call starts
    # failing, open the Space page -> "Use via API" link to see the
    # current parameter names and update this call accordingly.
    raw_result = client.predict(
        image=handle_file(image_path),
        prompt=f"Locate all the instances that match: {query}.",
        api_name="/predict"
    )

    with PILImage.open(image_path) as im:
        width, height = im.size

    return _parse_locateanything_output(raw_result, width, height, query)


# ---------------------------------------------------------------------
# Shared output parser
# ---------------------------------------------------------------------
def _parse_locateanything_output(raw_result, img_width, img_height, query):
    """
    LocateAnything-3B returns text containing labels + box coordinates
    on a 0-1000 normalized scale. This function extracts that into a
    clean list of pixel-space bounding boxes.

    The model's raw output format can vary slightly (plain text with
    coordinate tuples, or a JSON-like structure depending on backend).
    This parser handles both: it first tries JSON, then falls back to
    a regex scan for "[x1, y1, x2, y2]" style coordinate groups.

    Returns:
        list[dict]: [{'label': str, 'confidence': float|None, 'bbox': [x1,y1,x2,y2]}]
    """
    detections = []

    # Normalize raw_result to a single string for parsing
    if isinstance(raw_result, (list, dict)):
        text = json.dumps(raw_result)
    else:
        text = str(raw_result)

    # --- Attempt 1: structured JSON with boxes -------------------------
    try:
        parsed = json.loads(text)
        items = parsed if isinstance(parsed, list) else parsed.get('boxes', [])
        for item in items:
            box = item.get('bbox') or item.get('box') or item.get('coordinates')
            if box and len(box) == 4:
                x1, y1, x2, y2 = box
                detections.append({
                    'label': item.get('label', query),
                    'confidence': item.get('confidence'),
                    'bbox': _scale_to_pixels(x1, y1, x2, y2, img_width, img_height)
                })
        if detections:
            return detections
    except (json.JSONDecodeError, AttributeError, TypeError):
        pass

    # --- Attempt 2: regex scan for [x1, y1, x2, y2] coordinate groups ---
    coord_pattern = re.findall(r'\[?\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\]?', text)
    for x1, y1, x2, y2 in coord_pattern:
        detections.append({
            'label': query,
            'confidence': None,  # the demo output doesn't always include a score
            'bbox': _scale_to_pixels(int(x1), int(y1), int(x2), int(y2), img_width, img_height)
        })

    return detections


def _scale_to_pixels(x1, y1, x2, y2, img_width, img_height):
    """
    LocateAnything-3B returns coordinates on a 0-1000 scale regardless
    of the actual image size. Convert to real pixel coordinates.
    """
    return [
        int(x1 / 1000 * img_width),
        int(y1 / 1000 * img_height),
        int(x2 / 1000 * img_width),
        int(y2 / 1000 * img_height),
    ]


def draw_custom_detections(image_path, output_path, detections, label):
    """
    Draws LocateAnything-3B bounding boxes onto an image, using a
    distinct dashed-style magenta color so custom/open-vocabulary
    detections are visually distinguishable from the solid-color
    YOLOv8 boxes drawn by utils/detector.py.

    Can be called on either the original image (if only doing a custom
    search) or on the YOLOv8-annotated image (to overlay both sets of
    boxes on one combined result).

    Args:
        image_path (str): image to draw on (read fresh from disk)
        output_path (str): where to save the result
        detections (list[dict]): output of detect_custom_objects()['detections']
        label (str): the object name to print on each box (the user's query)
    """
    import cv2

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")

    color = (255, 0, 255)  # magenta — reserved for custom/open-vocab detections

    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        _draw_dashed_rect(img, (x1, y1), (x2, y2), color, thickness=2, dash_len=10)

        conf = det.get('confidence')
        text = f"{label}" + (f" {conf:.2f}" if conf is not None else " (custom)")
        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - text_h - 6), (x1 + text_w, y1), color, -1)
        cv2.putText(img, text, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.imwrite(output_path, img)


def _draw_dashed_rect(img, pt1, pt2, color, thickness=2, dash_len=10):
    """
    OpenCV has no built-in dashed rectangle, so this draws one manually
    by stepping along each edge in dash_len increments. Purely cosmetic
    — makes it obvious at a glance which boxes came from the custom
    open-vocabulary search vs. the trained YOLOv8 model.
    """
    import cv2

    x1, y1 = pt1
    x2, y2 = pt2

    def dashed_line(p1, p2):
        x1, y1 = p1
        x2, y2 = p2
        dist = max(int(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5), 1)
        steps = max(dist // dash_len, 1)
        for i in range(0, steps, 2):
            sx = x1 + (x2 - x1) * i / steps
            sy = y1 + (y2 - y1) * i / steps
            ex = x1 + (x2 - x1) * min(i + 1, steps) / steps
            ey = y1 + (y2 - y1) * min(i + 1, steps) / steps
            cv2.line(img, (int(sx), int(sy)), (int(ex), int(ey)), color, thickness)

    dashed_line((x1, y1), (x2, y1))  # top
    dashed_line((x2, y1), (x2, y2))  # right
    dashed_line((x2, y2), (x1, y2))  # bottom
    dashed_line((x1, y2), (x1, y1))  # left


# ---------------------------------------------------------------------
# Public entry point used by app.py
# ---------------------------------------------------------------------
def detect_custom_objects(image_path, query):
    """
    Find and count a user-described object that the trained YOLOv8
    model doesn't know. Tries the local GPU backend first, then falls
    back to NVIDIA's hosted Hugging Face Space.

    Args:
        image_path (str): path to the (preprocessed) drone image
        query (str): plain-English description, e.g. "boat" or
                      "the man in the red shirt"

    Returns:
        dict: {
            'label': str,           # the query, used as the display name
            'count': int,
            'detections': list[dict],  # per-instance boxes for drawing
            'backend_used': 'local' | 'remote'
        }

    Raises:
        RuntimeError: if neither backend is available, or both fail
                      (e.g. no GPU and the HF Space is unreachable)
    """
    query = query.strip()
    if not query:
        raise ValueError("A description of the object to find is required.")

    errors = []

    if _check_local_backend():
        try:
            detections = _detect_local(image_path, query)
            return {
                'label': query,
                'count': len(detections),
                'detections': detections,
                'backend_used': 'local'
            }
        except Exception as e:
            errors.append(f"Local GPU backend failed: {e}")

    if _check_remote_backend():
        try:
            detections = _detect_remote(image_path, query)
            return {
                'label': query,
                'count': len(detections),
                'detections': detections,
                'backend_used': 'remote'
            }
        except Exception as e:
            errors.append(f"Remote HF Space backend failed: {e}")

    if not errors:
        raise RuntimeError(
            "Custom object detection is unavailable: no NVIDIA GPU detected "
            "and the 'gradio_client' library is not installed for the remote "
            "backend. Install it with: pip install gradio_client"
        )

    raise RuntimeError(
        "Custom object detection failed on all available backends: " + " | ".join(errors)
    )
