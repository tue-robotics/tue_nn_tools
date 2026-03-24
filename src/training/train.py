from pathlib import Path
from ultralytics import YOLO
import yaml

def train_model(config):
    with open(config['train_config']) as f:
        train_cfg = yaml.safe_load(f)

    model = YOLO(config['base_model'])

    results = model.train(
        data=config['dataset_config'],
        epochs=train_cfg['epochs'],
        batch=train_cfg['batch'],
        imgsz=train_cfg['imgsz'],
        name=config['experiment_name'],
        project=config['results_dir'],
        device=train_cfg['device'],
        freeze=train_cfg.get('freeze', 22)
    )

    return Path(results.save_dir) / 'weights' / 'best.pt'