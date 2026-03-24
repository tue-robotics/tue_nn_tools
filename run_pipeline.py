from pathlib import Path
import yaml
import shutil
from datetime import datetime
from src.data.validate import validate_dataset
from src.training.train import train_model
from src.eval.evaluate import evaluate_and_compare
from compare_models import compare_models
from merge_and_split_datasets import create_data_yaml

def save_training_report(config, model_path, base_results, trained_results, custom_results, timestamp):
    """Save a human-readable training report"""
    report_dir = Path("runs/reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"report_{timestamp}.txt"

    with open("datasets/final_merged/data.yaml") as f:
        data = yaml.safe_load(f)
    
    all_names = data['names']
    coco_classes = all_names[:80]
    custom_classes = {i: name for i, name in enumerate(all_names) if i >= 80}

    retention = (trained_results.box.map50 / base_results.box.map50) * 100

    with open(config['train_config']) as f:
        train_cfg = yaml.safe_load(f)

    with open(report_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write(f"           {config.get('base_model')} TRAINING REPORT\n")
        f.write("=" * 60 + "\n")
        f.write(f"  Date:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"  Timestamp:  {timestamp}\n")
        f.write(f"  Model:      {model_path}\n")
        f.write(f"  Base Model: {config.get('base_model', 'yolov8n.pt')}\n")
        f.write("\n")

        f.write("=" * 60 + "\n")
        f.write("  TRAINING CONFIGURATION\n")
        f.write("=" * 60 + "\n")
        f.write(f"  Epochs:     {train_cfg.get('epochs', 'N/A')}\n")
        f.write(f"  Image Size: {train_cfg.get('imgsz', 'N/A')}\n")
        f.write(f"  Batch Size: {train_cfg.get('batch', 'N/A')}\n")
        f.write(f"  Freeze:     {train_cfg.get('freeze', 'N/A')}\n")
        f.write(f"  Dataset:    {config.get('dataset_config', 'N/A')}\n")
        f.write("\n")

        f.write("=" * 60 + "\n")
        f.write("  CLASSES\n")
        f.write("=" * 60 + "\n")
        f.write(f"  Total classes: {len(all_names)}\n")
        f.write(f"  COCO classes:  {len(coco_classes)} (0-79)\n")
        f.write(f"  Custom classes added this run:\n")
        for class_id, name in custom_classes.items():
            f.write(f"    - Class {class_id}: {name}\n")
        f.write("\n")

        f.write("=" * 60 + "\n")
        f.write("  COCO RETENTION (80 original classes)\n")
        f.write("=" * 60 + "\n")
        f.write(f"  Base yolov8n.pt mAP50:    {base_results.box.map50:.4f} ({base_results.box.map50:.1%})\n")
        f.write(f"  Trained model  mAP50:    {trained_results.box.map50:.4f} ({trained_results.box.map50:.1%})\n")
        f.write(f"  Base yolov8n.pt mAP50-95: {base_results.box.map:.4f}\n")
        f.write(f"  Trained model  mAP50-95: {trained_results.box.map:.4f}\n")
        f.write(f"\n  Retention Score: {retention:.1f}%")
        if retention >= 90:
            f.write("  Excellent\n")
        elif retention >= 80:
            f.write("  Good\n")
        else:
            f.write("  Needs improvement\n")
        f.write("\n")

        f.write("=" * 60 + "\n")
        f.write("  CUSTOM CLASS PERFORMANCE\n")
        f.write("=" * 60 + "\n")
        for class_id, name in custom_classes.items():
            result = custom_results.get(class_id)
            if result:
                recall, detections, total = result
                if recall is not None:
                    status = "Excellent" if recall > 0.9 else "Needs improvement"
                    f.write(f"  {name} (class {class_id}):\n")
                    f.write(f"    Recall: {recall:.1%} ({detections}/{total})  {status}\n")
                else:
                    f.write(f"  {name} (class {class_id}): {detections} detections (no ground truth)\n")
            else:
                f.write(f"  {name} (class {class_id}): No detections\n")
        f.write("\n")

        f.write("=" * 60 + "\n")
        f.write("  OVERALL VERDICT\n")
        f.write("=" * 60 + "\n")
        all_custom_good = all(
            r[0] is not None and r[0] > 0.9
            for r in custom_results.values() if r[0] is not None
        )
        f.write(f"  COCO Retention:   {'Good' if retention >= 80 else 'Poor'} ({retention:.1f}%)\n")
        f.write(f"  Custom Classes:   {'All excellent' if all_custom_good else 'Some need work'}\n")
        f.write("=" * 60 + "\n")

    print(f"Report saved to: {report_path}")
    return report_path

def run_pipeline(config_path="config.yaml", clean_start=True, run_comparison=True):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if clean_start:
        runs_dir = Path(config['results_dir']) / config['experiment_name']
        if runs_dir.exists():
            backup_dir = Path("runs/previous_runs") / timestamp
            shutil.copytree(runs_dir, backup_dir)
            print(f"Previous model backed up to: {backup_dir}")
            shutil.rmtree(runs_dir)
            print("Cleaned old runs")

    print("\n=== STEP 1: Dataset Validation ===")
    data_yaml = Path(config['dataset_config'])
    if not data_yaml.exists():
        print("data.yaml not found, generating...")
        create_data_yaml(data_yaml.parent, config_path=config_path)
    validate_dataset(config['dataset_config'])

    print("\n=== STEP 2: Training ===")
    model_path = train_model(config)
    print(f"  Trained model: {model_path}")

    if not Path(model_path).exists():
        raise FileNotFoundError(f"Training failed - model not found at {model_path}")

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    saved_model_path = models_dir / f"model_{timestamp}.pt"
    shutil.copy2(model_path, saved_model_path)
    print(f"Model saved to: {saved_model_path}")

    latest_path = models_dir / "latest.pt"
    shutil.copy2(model_path, latest_path)
    print(f"Model saved to: {models_dir / 'latest.pt'} (latest)")

    print("\n=== STEP 3: Evaluation ===")
    evaluate_and_compare(
        model_path,
        config['dataset_config'],
        base_model=config.get('base_model', 'yolov8n.pt')
    )

    if run_comparison:
        print("\n=== STEP 4: Model Comparison ===")
        base_results, trained_results, custom_results = compare_models(
            trained_model_path=model_path,
            return_results=True,
            config_path=config_path
        )

        print("\n=== STEP 5: Saving Report ===")
        save_training_report(
            config, saved_model_path,
            base_results, trained_results, custom_results,
            timestamp
        )

    print("\nPipeline complete!")
    print(f"  Model saved at: {saved_model_path}")
    print(f"  Latest model:   {latest_path}")

if __name__ == "__main__":
    run_pipeline(
        clean_start=True,
        run_comparison=True
    )