# Simple YOLOv8 Project Instructions

This is a minimal setup for loading and running YOLOv8 models.

## Project Structure
- `src/inference.py` - Simple inference examples following official docs
- `data/` - Put your images and datasets here
- `models/` - Model weights will be downloaded/saved here

## Key Usage Patterns

### Basic YOLOv8 Usage (from official docs)
```python
from ultralytics import YOLO

# Load a model
model = YOLO("yolov8n.pt")

# Display model info
model.info()

# Train (if you have data)
results = model.train(data="coco8.yaml", epochs=100, imgsz=640)

# Run inference
results = model("path/to/image.jpg")
```

### Simple Workflow
1. Install: `pip install ultralytics`
2. Load model: `model = YOLO("yolov8n.pt")`
3. Run inference: `results = model("image.jpg")`

## Dependencies
- Just `ultralytics` - it handles everything else automatically

## Development Notes
- Keep it simple - ultralytics handles most complexity
- Follow the official examples from the ultralytics documentation
- Put test images in `data/` directory
- Model weights auto-download on first use