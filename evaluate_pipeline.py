import os
import json
import glob
import random
import shutil
import cv2
import yaml
from ultralytics import YOLO
import fiftyone as fo
import fiftyone.zoo as foz

# Load config
with open("config_evaluate.yaml", "r") as f:
    _cfg = yaml.safe_load(f)

DATASET = _cfg["dataset"]
IMG_SIZE = _cfg["img_size"]
CONF = _cfg["conf"]
IOU = _cfg["iou"]
DEVICE = _cfg["device"]
MODEL_PATHS = _cfg["model_paths"]
REPORTS_DIR = _cfg["reports_dir"]
OUTPUT_DIR = _cfg["output_dir"]

def evaluate_model(name, path):
    print(f"\nEvaluating {name}...")
    model = YOLO(path)
    results = model.val(
        data=DATASET,
        imgsz=IMG_SIZE,
        conf=CONF,
        iou=IOU,
        device=DEVICE,
        verbose=False
    )
    metrics = results.box
    return {
        "mAP50": float(metrics.map50.mean()),
        "mAP50-95": float(metrics.map.mean()),
        "precision": float(metrics.mp.mean()),
        "recall": float(metrics.mr.mean()),
        "f1": float(metrics.f1.mean())
    }

def generate_class_colors(names):
    random.seed(42)  # reproducible
    return {i: (random.randint(0,255), random.randint(0,255), random.randint(0,255))
            for i in names.keys()}

def visualize_predictions(model_path, image_path, output_dir="output_predictions"):
    os.makedirs(output_dir, exist_ok=True)
    model = YOLO(model_path)

    # Get class names dynamically
    names = model.names
    colors = generate_class_colors(names)

    # Run inference
    results = model.predict(source=image_path, conf=CONF, iou=IOU, device=DEVICE)

    for r in results:
        img = r.orig_img.copy()

        if r.boxes is None:
            continue

        boxes = r.boxes.xyxy.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy().astype(int)
        scores = r.boxes.conf.cpu().numpy()

        for box, cls, score in zip(boxes, classes, scores):
            x1, y1, x2, y2 = map(int, box)

            color = colors[cls]
            label = f"{names[cls]} {score:.2f}"

            # Draw box
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            # Draw label
            cv2.putText(img, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Save annotated image
        filename = os.path.basename(image_path)
        save_path = os.path.join(output_dir, f"pred_{filename}")
        cv2.imwrite(save_path, img)
        print(f"Saved: {save_path}")

def download_and_export_openimages(export_dir):
    dataset = foz.load_zoo_dataset(
        "open-images-v7",
        split="validation",
        label_types=["detections"],
        max_samples=500,
        seed=42,
        shuffle=True,
    )

    schema = dataset.get_field_schema()
    label_field = next(
        (name for name, field in schema.items()
         if hasattr(field, "document_type")
         and "Detections" in type(field.document_type).__name__
         or "Detections" in str(field)),
        None,
    )
    if label_field is None:
        print("Available fields:", list(schema.keys()))
        raise RuntimeError("Could not find a Detections field in the dataset.")

    print(f"Using label field: '{label_field}'")
    view = dataset.exists(label_field)

    if os.path.exists(export_dir):
        shutil.rmtree(export_dir)
    print(f"Samples with annotations: {len(view)}")
    view.export(
        export_dir=export_dir,
        dataset_type=fo.types.YOLOv5Dataset,
        label_field=label_field,
        split="val",
    )

    # Patch dataset.yaml: YOLO requires both 'train' and 'val' keys
    dataset_yaml_path = os.path.join(export_dir, "dataset.yaml")
    with open(dataset_yaml_path, "r") as f:
        dataset_cfg = yaml.safe_load(f)
    if "train" not in dataset_cfg:
        dataset_cfg["train"] = dataset_cfg["val"]
        with open(dataset_yaml_path, "w") as f:
            yaml.dump(dataset_cfg, f, default_flow_style=False, allow_unicode=True)


if __name__ == "__main__":
    OPENIMAGES_DIR = _cfg["openimages_dir"]
    download_and_export_openimages(OPENIMAGES_DIR)

    # RUN EVALUATIONS
    all_results = {}
    for name, path in MODEL_PATHS.items():
        all_results[name] = evaluate_model(name, path)

    # PRINT RESULTS
    print("\n=== RESULTS ===")
    for model_name, metrics in all_results.items():
        print(f"\n{model_name}:")
        for k, v in metrics.items():
            try:
                print(f"  {k}: {float(v):.4f}")
            except Exception:
                print(f"  {k}: {v}")

    # COMPARE MODELS
    print("\n=== COMPARISON ===")
    model_names = list(all_results.keys())
    comparison = {}
    for metric in all_results[model_names[0]].keys():
        best_model = max(model_names, key=lambda m: all_results[m][metric])
        comparison[metric] = best_model
        print(f"{metric}: best = {best_model}")

    # SAVE RESULTS
    os.makedirs(REPORTS_DIR, exist_ok=True)
    report = {
        "dataset": DATASET,
        "results": all_results,
        "comparison": comparison
    }
    report_path = os.path.join(REPORTS_DIR, "evaluation_results.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=4)

    for image_path in glob.glob(os.path.join(OPENIMAGES_DIR, "images", "val", "*.jpg")):
        visualize_predictions("yolo26n.pt", image_path, output_dir=OUTPUT_DIR)

    print(f"\nResults saved to {report_path}")