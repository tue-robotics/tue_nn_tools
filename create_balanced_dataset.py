from pathlib import Path
from collections import Counter
import shutil
import random
import zipfile
from ultralytics.data.utils import download

def clean_previous_downloads():
    """Remove any previous incomplete downloads"""
    files_to_remove = [
        Path("val2017.zip"),
        Path("val2017"),
        Path("coco"),
        Path("datasets/coco_balanced")
    ]
    
    for path in files_to_remove:
        if path.exists():
            if path.is_dir():
                shutil.rmtree(path)
                print(f"Removed directory: {path}")
            else:
                path.unlink()
                print(f"Removed file: {path}")

def download_coco_validation():
    """Download COCO val2017 dataset fresh"""
    print("\n=== Downloading COCO Validation Set ===")
    
    # Download labels
    print("Downloading labels...")
    download(url="https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels-segments.zip")
    
    # Download validation images
    print("\nDownloading validation images (778 MB)...")
    download(url="http://images.cocodataset.org/zips/val2017.zip")
    
    # Extract val2017.zip
    print("\nExtracting images...")
    with zipfile.ZipFile("val2017.zip", 'r') as zip_ref:
        zip_ref.extractall(".")
    
    print("✓ Download complete!")

def create_balanced_subset(instances_per_class=100):
    """Create balanced COCO subset"""
    
    coco_img_path = Path("val2017")
    coco_labels_path = Path("coco/labels/val2017")
    output_path = Path("datasets/coco_balanced")
    
    # Create output folders
    (output_path / "images").mkdir(parents=True, exist_ok=True)
    (output_path / "labels").mkdir(parents=True, exist_ok=True)
    
    print(f"\nFound {len(list(coco_img_path.glob('*.jpg')))} images")
    print(f"Found {len(list(coco_labels_path.glob('*.txt')))} labels")
    
    # Map classes to images
    class_to_images = {i: [] for i in range(80)}
    
    print("\nAnalyzing labels...")
    for label_file in coco_labels_path.glob("*.txt"):
        with open(label_file) as f:
            classes_in_image = set()
            for line in f:
                class_id = int(line.split()[0])
                classes_in_image.add(class_id)
        
        for cls_id in classes_in_image:
            class_to_images[cls_id].append(label_file.stem)
    
    # Select balanced subset
    selected_images = set()
    class_counts = Counter()
    
    print(f"Selecting {instances_per_class} instances per class...")
    for cls_id in range(80):
        available = class_to_images[cls_id]
        random.shuffle(available)
        
        for img_name in available:
            if class_counts[cls_id] >= instances_per_class:
                break
            
            selected_images.add(img_name)
            
            label_file = coco_labels_path / f"{img_name}.txt"
            with open(label_file) as f:
                for line in f:
                    if int(line.split()[0]) == cls_id:
                        class_counts[cls_id] += 1
    
    # Copy selected files
    print(f"\nCopying {len(selected_images)} images...")
    for img_name in selected_images:
        img_file = coco_img_path / f"{img_name}.jpg"
        label_file = coco_labels_path / f"{img_name}.txt"
        
        if img_file.exists():
            shutil.copy(img_file, output_path / "images" / f"{img_name}.jpg")
        if label_file.exists():
            shutil.copy(label_file, output_path / "labels" / f"{img_name}.txt")
    
    print(f"\n✓ Balanced dataset created!")
    print(f"Location: {output_path}")
    print(f"Images: {len(list((output_path / 'images').glob('*.jpg')))}")

if __name__ == "__main__":
    # Clean everything first
    clean_previous_downloads()
    
    # Fresh download
    download_coco_validation()
    
    # Create balanced subset
    create_balanced_subset(instances_per_class=100)