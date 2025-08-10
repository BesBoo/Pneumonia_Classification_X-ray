import pytest
import tempfile
import shutil
from pathlib import Path
import numpy as np
import cv2
import pandas as pd
import json

@pytest.fixture(scope="session")
def temp_data_dir():
    """Create temporary data directory for testing"""
    temp_dir = tempfile.mkdtemp()
    
    # Create directory structure
    data_dir = Path(temp_dir) / "chest_xray"
    for split in ['train', 'test']:
        for class_name in ['NORMAL', 'PNEUMONIA']:
            (data_dir / split / class_name).mkdir(parents=True, exist_ok=True)
    
    # Create sample images
    for split in ['train', 'test']:
        for class_name in ['NORMAL', 'PNEUMONIA']:
            folder = data_dir / split / class_name
            for i in range(5):  # 5 samples per class/split
                img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                cv2.imwrite(str(folder / f"sample_{i}.jpg"), img)
    
    yield str(data_dir)
    
    # Cleanup
    shutil.rmtree(temp_dir)

@pytest.fixture(scope="session")
def sample_config():
    """Sample configuration for testing"""
    return {
        'pipeline': {
            'cpu_settings': {
                'num_workers': 2,
                'batch_size_train': 4,
                'batch_size_val': 8,
                'prefetch_factor': 1,
                'persistent_workers': False,
                'pin_memory': False
            },
            'memory': {
                'max_memory_gb': 2,
                'cache_preprocessed': False,
                'garbage_collection_frequency': 10
            },
            'data_loading': {
                'shuffle_train': True,
                'drop_last': False,
                'timeout': 10
            },
            'class_balance': {
                'method': 'weighted_sampling',
                'weights': None
            },
            'monitoring': {
                'log_memory_usage': True,
                'log_loading_time': True,
                'save_sample_batches': True
            }
        }
    }

@pytest.fixture
def sample_image():
    """Create sample image for testing"""
    return np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)