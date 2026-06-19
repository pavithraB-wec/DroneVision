"""
DroneVision AI - YOLOv8 Training Script
==========================================
Trains a custom YOLOv8 model on your annotated drone dataset.

ML PIPELINE THIS SCRIPT COVERS:
    Data Preprocessing -> Train YOLOv8 -> Model Validation -> Model Testing

PREREQUISITES:
1. Collect drone images (minimum 1000, varied altitudes/weather/lighting).
2. Annotate them in Roboflow with bounding boxes for each class:
   tree, building, vehicle, water_body, road, crop, house, electric_pole
   (add any custom classes as needed).
3. Export the annotated dataset from Roboflow in "YOLOv8" format.
   This gives you a folder structure like:

   dataset/
     ├── data.yaml
     ├── train/images, train/labels
     ├── valid/images, valid/labels
     └── test/images,  test/labels

4. Place that exported 'dataset/' folder in this project's root.

USAGE:
    python train_model.py
"""

from ultralytics import YOLO


def train_yolov8(data_yaml='dataset/data.yaml', epochs=100, img_size=640, batch=16):
    """
    Train a YOLOv8 model on the custom drone dataset.

    Args:
        data_yaml (str): path to the data.yaml file exported from Roboflow
        epochs (int): number of training epochs
        img_size (int): training image size (square)
        batch (int): batch size (reduce if you run out of GPU memory)
    """
    # Start from a pretrained YOLOv8 model (transfer learning).
    # 'yolov8s.pt' = small model, good balance of speed/accuracy for drone imagery.
    # Use 'yolov8n.pt' for faster training on limited hardware,
    # or 'yolov8m.pt'/'yolov8l.pt' for higher accuracy with more compute.
    model = YOLO('yolov8s.pt')

    # --- Train -----------------------------------------------------------
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=img_size,
        batch=batch,
        patience=20,          # early stopping if no improvement
        project='runs/train',
        name='dronevision_yolov8',
        augment=True,         # built-in augmentations help with weather/lighting variance
        device=0              # use GPU 0; set to 'cpu' if no GPU available
    )

    print("Training complete. Best weights saved to:")
    print("runs/train/dronevision_yolov8/weights/best.pt")
    return results


def validate_model(weights='runs/train/dronevision_yolov8/weights/best.pt',
                    data_yaml='dataset/data.yaml'):
    """
    Run validation to compute mAP, precision, recall.
    Target: mAP50 > 0.90 to meet the >90% accuracy requirement.
    """
    model = YOLO(weights)
    metrics = model.val(data=data_yaml)
    print(f"mAP50:    {metrics.box.map50:.3f}")
    print(f"mAP50-95: {metrics.box.map:.3f}")
    print(f"Precision: {metrics.box.mp:.3f}")
    print(f"Recall:    {metrics.box.mr:.3f}")
    return metrics


def test_on_image(weights='runs/train/dronevision_yolov8/weights/best.pt',
                   image_path='dataset/test/images/sample.jpg'):
    """
    Quick test: run inference on a single image and display results.
    """
    model = YOLO(weights)
    results = model.predict(source=image_path, conf=0.4, save=True)
    print(f"Detected {len(results[0].boxes)} objects.")
    print("Annotated image saved to runs/predict/")
    return results


if __name__ == '__main__':
    # Step 1: Train
    train_yolov8(epochs=100, img_size=640, batch=16)

    # Step 2: Validate
    validate_model()

    # Step 3 (optional): quick test
    # test_on_image()

    # ------------------------------------------------------------------
    # DEPLOYMENT: copy the resulting best.pt to the Flask app's models/ folder
    #   cp runs/train/dronevision_yolov8/weights/best.pt models/best.pt
    # ------------------------------------------------------------------
