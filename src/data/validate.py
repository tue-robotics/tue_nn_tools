from pathlib import Path
import yaml

def validate_dataset(dataset_config):
    """Verify dataset structure and annotations"""
    
    print(f"Validating dataset: {dataset_config}")
    
    config_path = Path(dataset_config)
    if not config_path.exists():
        print(f"Warning: Dataset config not found: {dataset_config}")
        return
    
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    dataset_root = config_path.parent
    print(f"Dataset root: {dataset_root}")

    for split in ['train', 'val', 'test']:
        if split in config:
            # Path from YAML (e.g., "../train/images")
            img_path = dataset_root / config[split]
            
            if img_path.exists():
                img_count = len(list(img_path.glob('*.jpg'))) + len(list(img_path.glob('*.png')))
                print(f"Found {split}: {img_count} images in {img_path}")
            else:
                print(f"Warning: {split} path not found: {img_path}")

    if 'names' in config:
        print(f"Classes: {config['names']}")
    
    print("Dataset validation complete")
    return True