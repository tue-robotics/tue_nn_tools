from ultralytics import YOLO
import yaml
from pathlib import Path

def evaluate_and_compare(trained_model_path, test_data_config, base_model=None):
    """Evaluate trained model on test set"""
    
    print("Evaluating trained model on test set...")
    trained_model = YOLO(trained_model_path)
    trained_metrics = trained_model.val(data=test_data_config, split='test')
    
    print("\n=== TEST SET RESULTS ===")
    print(f"mAP50:    {trained_metrics.box.map50:.4f} ({trained_metrics.box.map50*100:.1f}%)")
    print(f"mAP50-95: {trained_metrics.box.map:.4f} ({trained_metrics.box.map*100:.1f}%)")
    
    results_file = Path(trained_model_path).parent / 'test_metrics.yaml'
    with open(results_file, 'w') as f:
        yaml.dump({
            'map50': float(trained_metrics.box.map50),
            'map50_95': float(trained_metrics.box.map)
        }, f)
    
    print(f"\nResults saved to: {results_file}")
    return trained_metrics