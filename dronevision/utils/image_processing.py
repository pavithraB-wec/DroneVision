"""
Image Preprocessing Module (OpenCV)
====================================
Drone images often have noise, low contrast, and inconsistent sizes.
This module cleans them up BEFORE they go to the YOLOv8 model, which
improves detection accuracy.

Steps performed:
1. Read image
2. Resize to a standard size (keeps aspect ratio, max dimension 1280px)
3. Denoise using Non-Local Means Denoising
4. Improve contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)
5. Save processed image and return its path
"""

import os
import cv2
import numpy as np


def preprocess_image(image_path, max_dimension=1280):
    """
    Minimal preprocessing: just resize & basic denoise.
    Detector.py now handles aggressive enhancement internally for accuracy.

    Args:
        image_path (str): path to the original uploaded image
        max_dimension (int): maximum width/height after resize

    Returns:
        str: path to the processed image (saved alongside the original)
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")

    # 1. Resize (preserve aspect ratio) -----------------------------------
    h, w = img.shape[:2]
    scale = max_dimension / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)),
                          interpolation=cv2.INTER_AREA)

    # 2. Light bilateral denoise (preserve edges) --------------------------
    denoised = cv2.bilateralFilter(img, 5, 50, 50)

    # 3. Save ---------------------------------------------------------------
    base, ext = os.path.splitext(image_path)
    processed_path = f"{base}_processed{ext}"
    cv2.imwrite(processed_path, denoised)

    return processed_path

# (removed - detector.py now handles all enhancement internally)

