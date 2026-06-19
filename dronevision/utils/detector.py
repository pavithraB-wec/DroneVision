"""
YOLOv8 Object Detection & Counting Module (Aerial/Drone Optimized)
==================================================================
Production-grade detector for overhead drone imagery using:
- YOLOv8-M (medium model for accuracy + speed balance)
- Aggressive aerial preprocessing (CLAHE, edge enhancement, sharpening)
- Multi-scale detection for small overhead objects
- Confidence calibration for 0.2-0.35 range (typical for aerial)

Model file: models/best.pt
  - Custom-trained YOLOv8 on drone dataset preferred
  - Falls back to 'yolov8m.pt' (COCO) for instant testing
  - Much better than nano for detecting small overhead vehicles
"""

import cv2
import numpy as np
from ultralytics import YOLO


class YOLODetector:
    def __init__(self, model_path='models/best.pt', confidence_threshold=0.25):
        """
        Args:
            model_path (str): path to trained YOLOv8 .pt weights
            confidence_threshold (float): minimum confidence (0.2-0.35 for aerial)
        """
        # Try custom model first, fall back to medium (not nano)
        try:
            self.model = YOLO(model_path)
            print(f"✓ Loaded model: {model_path}")
        except Exception as e:
            print(f"Model {model_path} not found ({e}), using yolov8m.pt (COCO medium)")
            self.model = YOLO('yolov8m.pt')  # Medium > Nano for small objects
        
        self.confidence_threshold = confidence_threshold
        self.class_names = self.model.names
        print(f"✓ Model classes: {self.class_names}")

    def detect_and_count(self, image_path, output_path):
        """
        Run detection on a drone image with aerial-optimized preprocessing.

        Args:
            image_path (str): path to preprocessed input image
            output_path (str): where to save the annotated result image

        Returns:
            detections (list[dict]): raw per-box detection info
            counts (dict): {class_name: {'count': int, 'avg_confidence': float}}
        """
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")

        # --- Enhanced aerial preprocessing ---
        img_enhanced = self._enhance_aerial_image(img)

        # --- Multi-scale inference (original + 1.5x upscale) ---
        all_detections = []
        all_confidences = {}

        for scale_idx, img_input in enumerate([img_enhanced, cv2.resize(img_enhanced, None, fx=1.5, fy=1.5)]):
            results = self.model.predict(
                source=img_input,
                conf=self.confidence_threshold,
                iou=0.4,
                verbose=False
            )

            for result in results:
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    cls_name = self.class_names[cls_id]
                    confidence = float(box.conf[0])

                    # Scale coordinates back if using upscaled input
                    if scale_idx == 1:
                        xyxy = box.xyxy[0] / 1.5
                    else:
                        xyxy = box.xyxy[0]

                    x1, y1, x2, y2 = map(int, xyxy)

                    all_detections.append({
                        'class': cls_name,
                        'confidence': confidence,
                        'bbox': [x1, y1, x2, y2]
                    })
                    all_confidences.setdefault(cls_name, []).append(confidence)

        # --- Draw on enhanced image ---
        img_annotated = img_enhanced.copy()
        for det in all_detections:
            x1, y1, x2, y2 = det['bbox']
            cls_name = det['class']
            confidence = det['confidence']

            # Clamp to bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img_annotated.shape[1], x2), min(img_annotated.shape[0], y2)

            cls_id = list(self.class_names.values()).index(cls_name) if isinstance(self.class_names, dict) else list(self.class_names).index(cls_name)
            color = self._get_color(cls_id)
            cv2.rectangle(img_annotated, (x1, y1), (x2, y2), color, 3)

            label = f"{cls_name} {confidence:.2f}"
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img_annotated, (x1, y1 - text_h - 10), (x1 + text_w + 5, y1), color, -1)
            cv2.putText(img_annotated, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imwrite(output_path, img_annotated)
        print(f"✓ Saved annotated image: {output_path}")

        # --- Build counts summary ---
        counts = {}
        for cls_name, conf_list in all_confidences.items():
            counts[cls_name] = {
                'count': len(conf_list),
                'avg_confidence': sum(conf_list) / len(conf_list)
            }

        if counts:
            print(f"✓ Detections: {counts}")
        else:
            print("⚠ No objects detected")
        return all_detections, counts

    def _enhance_aerial_image(self, img):
        """
        Aggressive enhancement for overhead/drone imagery:
        - Bilateral filter for edge-preserving denoise
        - Extreme CLAHE for contrast boost
        - Unsharp mask sharpening
        - Edge enhancement overlay
        """
        # 1. Bilateral filter (preserve edges, remove noise)
        denoised = cv2.bilateralFilter(img, 9, 75, 75)

        # 2. Extreme CLAHE on luminance
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))
        l_enhanced = clahe.apply(l)

        lab_enhanced = cv2.merge((l_enhanced, a, b))
        enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

        # 3. Aggressive unsharp mask
        enhanced = self._unsharp_mask(enhanced, kernel_size=5, strength=2.5)

        # 4. Edge enhancement (helps YOLOv8 detect vehicle boundaries)
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        enhanced = cv2.addWeighted(enhanced, 0.85, edges_bgr, 0.15, 0)

        return enhanced

    @staticmethod
    def _unsharp_mask(img, kernel_size=5, strength=1.0):
        """Apply unsharp mask sharpening."""
        blurred = cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)
        sharpened = cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)
        return sharpened

    @staticmethod
    def _get_color(class_id):
        """Deterministic color per class."""
        colors = [
            (76, 175, 80),    # green   - trees
            (244, 67, 54),    # red     - buildings
            (33, 150, 243),   # blue    - vehicles
            (0, 188, 212),    # cyan    - water bodies
            (158, 158, 158),  # gray    - roads
            (255, 193, 7),    # yellow  - crops
            (156, 39, 176),   # purple  - houses
            (255, 87, 34),    # orange  - electric poles
        ]
        return colors[class_id % len(colors)]
