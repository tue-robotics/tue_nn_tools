# Load multiple model results, compare metrics, visualize performance differences

from pathlib import Path
import yaml

def compare_models(results_dir='runs'):
    """Compare metrics across all trained models"""
    runs = Path(results_dir).glob('*/weights/metrics.yaml')
    
    print("\n=== Model Comparison ===")
    for run in runs:
        with open(run) as f:
            metrics = yaml.safe_load(f)
        print(f"{run.parent.parent.name}: mAP50={metrics['map50']:.4f}")