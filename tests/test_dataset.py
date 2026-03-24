#  Unit tests for data preparation/validation

from src.data.validate import validate_dataset

def test_dataset_structure():
    """Test dataset has correct structure"""
    validate_dataset('data/dataset.yaml')
    print("Dataset test passed")