import os
import json
from ultralytics import YOLO

# CONFIG
DATASET = "C:\\COURSES\\train_yolov8\\datasets\\coco128\\coco128.yaml"
IMG_SIZE = 640
CONF = 0.001
IOU = 0.6
DEVICE = 0  # or "cpu"

MODEL_PATHS = {
    "yolov8n": "yolov8n.pt",
    "yolo26n": "yolo26n.pt"
}

REPORTS_DIR = "evaluation_reports"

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

if __name__ == "__main__":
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

    print(f"\nResults saved to {report_path}")