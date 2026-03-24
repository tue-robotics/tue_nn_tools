from ultralytics import YOLO
from pathlib import Path
import yaml

def get_custom_classes(data_yaml_path="datasets/final_merged/data.yaml"):
    """Get all custom classes (class_id > 79) from data.yaml"""
    with open(data_yaml_path) as f:
        data = yaml.safe_load(f)
    
    custom_classes = {}
    names = data['names']
    
    if isinstance(names, list):
        for class_id, name in enumerate(names):
            if class_id > 79:
                custom_classes[class_id] = name
    else:
        for class_id, name in names.items():
            if class_id > 79:
                custom_classes[class_id] = name
    
    return custom_classes

def test_custom_class(model, class_id, class_name, test_img_dir, test_lbl_dir):
    """Test detection for a single custom class"""
    class_images = []
    for lbl_file in test_lbl_dir.glob("*.txt"):
        with open(lbl_file) as f:
            if any(line.startswith(f"{class_id} ") for line in f):
                class_images.append(lbl_file.stem)
    
    if not class_images:
        print(f"    No test labels found for class {class_id}, checking all test images...")
        all_test_images = list(test_img_dir.glob("*.jpg"))[:20]
        detections = 0
        
        for img_path in all_test_images:
            results = model(img_path, verbose=False)
            for box in results[0].boxes:
                if int(box.cls[0]) == class_id:
                    detections += 1
        
        if detections > 0:
            return None, detections, "N/A (no ground truth)"
        else:
            return None, None, 0
    
    detections = 0
    total_instances = 0
    
    for img_name in class_images[:20]:
        img_path = test_img_dir / f"{img_name}.jpg"
        if not img_path.exists():
            continue

        with open(test_lbl_dir / f"{img_name}.txt") as f:
            gt_count = sum(1 for line in f if line.startswith(f"{class_id} "))
        total_instances += gt_count

        results = model(img_path, verbose=False)
        pred_count = sum(1 for box in results[0].boxes if int(box.cls[0]) == class_id)
        detections += min(pred_count, gt_count)
    
    recall = detections / total_instances if total_instances > 0 else 0
    return recall, detections, total_instances

def compare_models(trained_model_path=None, return_results=False, config_path="config.yaml"):
    """Compare trained model vs base YOLOv8n"""
    
    with open(config_path) as f:
        config = yaml.safe_load(f)

    base_model_path = config.get('comparison_models', ['yolov8n.pt'])[0]
    base_model = YOLO(base_model_path)
    print(f"  Base model: {base_model_path}")
    if trained_model_path is None:
        latest = Path("models/latest.pt")
        if latest.exists():
            trained_model_path = latest
            print(f"  Using latest model: {trained_model_path}")
        else:
            with open("config.yaml") as f:
                config = yaml.safe_load(f)
            trained_model_path = Path(config['results_dir']) / "weights" / "best.pt"
            print(f"  Using config model: {trained_model_path}")

    trained_model = YOLO(trained_model_path)
    print(f"  Loaded trained model from: {trained_model_path}")

    print("\nBase YOLOv8n:")
    base_results = base_model.val(data="coco128.yaml", verbose=True)

    print("\nTrained Model:")
    trained_results = trained_model.val(data="coco128.yaml", verbose=True)

    custom_classes = get_custom_classes()
    
    test_img_dir = Path("datasets/final_merged/test/images")
    test_lbl_dir = Path("datasets/final_merged/test/labels")

    print(f"\n=== Custom Classes Detection ===")
    print(f"Found {len(custom_classes)} custom class(es):\n")

    custom_results = {}
    for class_id, class_name in sorted(custom_classes.items()):
        result = test_custom_class(
            trained_model, class_id, class_name, test_img_dir, test_lbl_dir
        )
        custom_results[class_id] = result

        recall, detections, total = result
        if recall is None and detections is None:
            print(f"  {class_name} (class {class_id}): No test images or detections")
        elif recall is None:
            print(f"  {class_name} (class {class_id}):")
            print(f"    Detections: {detections} (no ground truth labels)")
            print(f"    Status: Manual verification needed")
        else:
            status = "Excellent" if recall > 0.9 else "Needs improvement"
            print(f"  {class_name} (class {class_id}):")
            print(f"    Recall: {recall:.1%} ({detections}/{total})")
            print(f"    Status: {status}")

    retention = (trained_results.box.map50 / base_results.box.map50) * 100
    print(f"\n=== SUMMARY ===")
    print(f"\nCOCO Performance (80 classes):")
    print(f"  Base:    {base_results.box.map50:.1%}")
    print(f"  Trained: {trained_results.box.map50:.1%}")
    print(f"  Retention: {retention:.1f}%")

    print(f"\nCustom Classes:")
    for class_id, class_name in sorted(custom_classes.items()):
        recall, detections, total = custom_results[class_id]
        if recall is not None:
            print(f"  {class_name}: {recall:.1%}")
        elif detections:
            print(f"  {class_name}: {detections} detections (no labels)")

    print(f"\nModel retained {retention:.0f}% COCO knowledge")
    print("Custom classes trained!")

    if return_results:
        return base_results, trained_results, custom_results

if __name__ == "__main__":
    compare_models()