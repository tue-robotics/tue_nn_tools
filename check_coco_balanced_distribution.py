from pathlib import Path
from collections import Counter
from ultralytics import YOLO

def check_coco_balanced_distribution():
    """Check instance count per class in balanced COCO subset"""
    
    # Load class names from YOLOv8
    model = YOLO("yolov8n.pt")
    class_names = model.names
    
    # Count instances
    label_dir = Path("datasets/coco_rebalanced/labels")
    class_counts = Counter()
    
    for label_file in label_dir.glob("*.txt"):
        with open(label_file) as f:
            for line in f:
                class_id = int(line.split()[0])
                class_counts[class_id] += 1
    
    # Display results
    print("=== COCO Balanced Dataset Distribution ===\n")
    print(f"{'Class ID':<10} {'Class Name':<20} {'Instances':<10}")
    print("-" * 40)
    
    total = 0
    for cls_id in sorted(class_counts.keys()):
        count = class_counts[cls_id]
        total += count
        print(f"{cls_id:<10} {class_names[cls_id]:<20} {count:<10}")
    
    print("-" * 40)
    print(f"Total instances: {total}")
    print(f"Classes present: {len(class_counts)}/80")
    print(f"Average per class: {total/len(class_counts):.1f}")
    
    # Check if balanced
    print("\n=== Balance Check ===")
    min_count = min(class_counts.values())
    max_count = max(class_counts.values())
    print(f"Min instances: {min_count}")
    print(f"Max instances: {max_count}")
    print(f"Target was: 100 instances per class")

if __name__ == "__main__":
    check_coco_balanced_distribution()