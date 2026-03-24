# Simple YOLOv8 Setup

A minimal setup for loading and running YOLOv8 models.

## Quick Start

### 1. Install YOLOv8

```bash
pip install ultralytics
```

### 2. Basic Usage (from official docs)

```python
from ultralytics import YOLO

# Load a COCO-pretrained YOLOv8n model
model = YOLO("yolov8n.pt")

# Display model information (optional)
model.info()

# Train the model on the COCO8 example dataset for 100 epochs
results = model.train(data="coco8.yaml", epochs=100, imgsz=640)

# Run inference with the YOLOv8n model on the 'bus.jpg' image
results = model("path/to/bus.jpg")
```

### 3. Using the inference script

```bash
# Run the simple inference script
python src/inference.py
```

## Project Structure

```
train_yolov8/
├── src/
│   └── inference.py     # Simple inference examples
├── data/                # Put your images/datasets here
├── models/              # Model weights will be saved here
├── requirements.txt     # Just ultralytics
└── README.md           # This file
```

That's it! The ultralytics package handles everything else automatically.