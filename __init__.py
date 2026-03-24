"""
Package initialization for YOLOv8 training project.
"""

__version__ = "0.1.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

from .train import train_model
from .test import test_model_performance, validate_model, benchmark_model
from .inference import process_image, process_video, process_directory, process_webcam
from .utils import (
    setup_directories,
    load_yaml,
    save_yaml,
    count_dataset_images,
    visualize_dataset_distribution,
    validate_dataset_structure,
    convert_bbox_format,
    visualize_annotations,
    backup_model,
    get_system_info,
    log_system_info
)

__all__ = [
    "train_model",
    "test_model_performance",
    "validate_model", 
    "benchmark_model",
    "process_image",
    "process_video",
    "process_directory",
    "process_webcam",
    "setup_directories",
    "load_yaml",
    "save_yaml",
    "count_dataset_images",
    "visualize_dataset_distribution",
    "validate_dataset_structure",
    "convert_bbox_format",
    "visualize_annotations",
    "backup_model",
    "get_system_info",
    "log_system_info"
]