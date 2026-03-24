from pathlib import Path
from collections import defaultdict
import shutil
import random
import yaml

def remap_label_file(src_label, dst_label, class_offset):
    """Copy label file with remapped class IDs"""
    with open(src_label) as f:
        lines = f.readlines()
    
    remapped = []
    for line in lines:
        parts = line.strip().split()
        if parts:
            parts[0] = str(int(parts[0]) + class_offset)
            remapped.append(" ".join(parts))
    
    with open(dst_label, 'w') as f:
        f.write("\n".join(remapped))

def collect_all_images(datasets):
    """Collect all images from all datasets with remapped labels into a temp pool"""
    all_images = []
    
    for dataset_config in datasets:
        dataset_path = Path(dataset_config['path'])
        dataset_name = dataset_config['name']
        class_offset = dataset_config.get('class_offset', 0)
        
        print(f"\n{dataset_name} (class offset: +{class_offset}):")
        
        total = 0
        has_splits = any((dataset_path / split).exists() for split in ['train', 'val', 'test'])
        
        if has_splits:
            for split in ['train', 'val', 'test']:
                split_path = dataset_path / split
                if not split_path.exists():
                    continue
                
                imgs = []
                for ext in ['*.jpg', '*.jpeg', '*.png']:
                    imgs.extend((split_path / 'images').glob(ext))
                
                for img in imgs:
                    lbl = split_path / 'labels' / f"{img.stem}.txt"
                    all_images.append({
                        'img': img,
                        'lbl': lbl if lbl.exists() else None,
                        'class_offset': class_offset,
                        'dataset': dataset_name
                    })
                total += len(imgs)
        else:
            print(f"  (flat structure - no train/val/test splits)")
            imgs = []
            for ext in ['*.jpg', '*.jpeg', '*.png']:
                imgs.extend((dataset_path / 'images').glob(ext))
            
            for img in imgs:
                lbl = dataset_path / 'labels' / f"{img.stem}.txt"
                all_images.append({
                    'img': img,
                    'lbl': lbl if lbl.exists() else None,
                    'class_offset': class_offset,
                    'dataset': dataset_name
                })
            total += len(imgs)
        
        print(f"  Total images: {total}")
    
    return all_images

def get_image_classes(item):
    """Get all class IDs present in an image's label file (after offset)"""
    if not item['lbl'] or not Path(item['lbl']).exists():
        return set()
    
    classes = set()
    with open(item['lbl']) as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                classes.add(int(parts[0]) + item['class_offset'])
    return classes

def balance_by_class(all_images, max_images_per_class=100, seed=42):
    """
    Balance images so each class has at most max_images_per_class images.
    Images with multiple classes count towards all their classes.
    """
    random.seed(seed)
    random.shuffle(all_images)

    # Count how many images selected per class
    class_counts = defaultdict(int)
    selected = []
    skipped = 0

    for item in all_images:
        classes = get_image_classes(item)

        if not classes:
            skipped += 1
            continue

        # Check if any class still needs more images
        if any(class_counts[c] < max_images_per_class for c in classes):
            selected.append(item)
            for c in classes:
                class_counts[c] += 1

    print(f"\n=== Balancing by class (max {max_images_per_class} per class) ===")
    print(f"  Selected:  {len(selected)} images")
    print(f"  Skipped:   {skipped} (no labels) + {len(all_images) - len(selected) - skipped} (class limit reached)")
    print(f"\n  Class counts (after balancing):")
    for class_id in sorted(class_counts.keys()):
        print(f"    Class {class_id:3d}: {class_counts[class_id]} images")

    return selected

def merge_and_split_datasets(
    datasets,
    output_path="datasets/final_merged",
    val_split=0.15,
    test_split=0.15,
    max_images_per_class=100,
    seed=42
):
    """
    Merge multiple datasets and resplit into train/val/test.
    Balances per class, not per dataset.

    Args:
        datasets: List of dicts with:
            - 'path': dataset path
            - 'name': dataset name
            - 'class_offset': class ID offset (default 0)
        val_split: Validation split ratio
        test_split: Test split ratio
        max_images_per_class: Max images per class (applies to all classes)
        seed: Random seed
    """
    random.seed(seed)
    output = Path(output_path)
    
    # Clean and recreate output
    if output.exists():
        print(f"\nCleaning existing {output}...")
        shutil.rmtree(output)
    
    for split in ['train', 'val', 'test']:
        (output / split / 'images').mkdir(parents=True, exist_ok=True)
        (output / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    print(f"\n=== Collecting all images ===")
    all_images = collect_all_images(datasets)

    # Balance per class
    balanced_images = balance_by_class(all_images, max_images_per_class, seed)
    
    # Shuffle and split
    random.shuffle(balanced_images)
    total = len(balanced_images)
    
    test_count = int(total * test_split)
    val_count = int(total * val_split)
    train_count = total - test_count - val_count
    
    splits = {
        'test': balanced_images[:test_count],
        'val': balanced_images[test_count:test_count + val_count],
        'train': balanced_images[test_count + val_count:]
    }
    
    print(f"\n=== Splitting dataset ===")
    print(f"  Total images: {total}")
    print(f"  Train: {train_count} ({100*(1-val_split-test_split):.0f}%)")
    print(f"  Val:   {val_count} ({100*val_split:.0f}%)")
    print(f"  Test:  {test_count} ({100*test_split:.0f}%)")
    
    # Copy files with remapped labels
    print(f"\n=== Copying files ===")
    for split_name, images in splits.items():
        for item in images:
            dst_img = output / split_name / 'images' / item['img'].name
            shutil.copy2(item['img'], dst_img)
            
            if item['lbl']:
                dst_lbl = output / split_name / 'labels' / item['lbl'].name
                if item['class_offset'] == 0:
                    shutil.copy2(item['lbl'], dst_lbl)
                else:
                    remap_label_file(item['lbl'], dst_lbl, item['class_offset'])
        
        print(f"  {split_name}: {len(images)} images copied")
    
    print(f"\nMerged dataset saved to: {output}")

def create_data_yaml(output_path, config_path="config.yaml"):
    """Auto-generate data.yaml from config custom_classes"""
    output = Path(output_path)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    coco_names = [
        'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
        'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
        'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
        'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
        'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
        'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
        'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
        'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
        'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
        'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush',
    ]

    for cls in sorted(config['custom_classes'], key=lambda x: x['id']):
        coco_names.append(cls['name'])

    data = {
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'nc': len(coco_names),
        'names': coco_names
    }

    yaml_path = output / 'data.yaml'
    with open(yaml_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    print(f"\nCreated {yaml_path}")
    print(f"  Total classes: {len(coco_names)}")


if __name__ == "__main__":
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    merge_cfg = config['merge']

    merge_and_split_datasets(
        datasets=merge_cfg['datasets'],
        output_path=merge_cfg['output_path'],
        val_split=merge_cfg['val_split'],
        test_split=merge_cfg['test_split'],
        max_images_per_class=merge_cfg['max_images_per_class'],
        seed=merge_cfg['seed']
    )

    create_data_yaml(merge_cfg['output_path'])