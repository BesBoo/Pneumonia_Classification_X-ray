import pytest
import numpy as np
import cv2
import tempfile
from pathlib import Path
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.image_processor import ImageProcessor
from src.data_validator import DatasetValidator

class TestPreprocessing:
    
    def test_image_resizing(self):
        """Test image resizing functionality"""
        processor = ImageProcessor()
        
        # Test various input sizes
        test_sizes = [(100, 150), (300, 200), (512, 512), (1024, 768)]
        target_size = 224
        
        for h, w in test_sizes:
            # Create test image
            img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
            
            # Test with aspect ratio maintained
            resized = processor.resize_image(img, target_size, maintain_aspect=True)
            assert resized.shape == (target_size, target_size, 3), \
                f"Expected ({target_size}, {target_size}, 3), got {resized.shape}"
            
            # Test without aspect ratio maintained
            resized_no_aspect = processor.resize_image(img, target_size, maintain_aspect=False)
            assert resized_no_aspect.shape == (target_size, target_size, 3), \
                f"Expected ({target_size}, {target_size}, 3), got {resized_no_aspect.shape}"
        
        print(" Image resizing test passed")
    
    def test_normalization_methods(self):
        """Test different normalization methods"""
        processor = ImageProcessor()
        
        # Create test image
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        # Test ImageNet normalization
        norm_imagenet = processor.normalize_image(img, method='imagenet')
        assert norm_imagenet.dtype == np.float32
        assert -3 < norm_imagenet.mean() < 3, "ImageNet normalized values should be reasonable"
        
        # Test MinMax normalization
        norm_minmax = processor.normalize_image(img, method='minmax')
        assert 0 <= norm_minmax.min() and norm_minmax.max() <= 1, "MinMax should be in [0, 1]"
        
        print(" Normalization methods test passed")
    
    def test_batch_processing(self, temp_data_dir):
        """Test batch processing functionality"""
        processor = ImageProcessor()
        
        # Process a small dataset
        metadata = processor.process_dataset(
            input_path=temp_data_dir,
            output_path=str(Path(temp_data_dir).parent / "processed"),
            target_size=224,
            norm_method='imagenet'
        )
        
        assert metadata['stats']['total_processed'] > 0, "Should process some images"
        assert metadata['stats']['failed'] == 0, "Should not fail on valid images"
        
        print(" Batch processing test passed")
    
    def test_data_validation(self, temp_data_dir):
        """Test data validation functionality"""
        validator = DatasetValidator(temp_data_dir)
        
        # Test folder structure validation
        assert validator.validate_folder_structure(), "Folder structure should be valid"
        
        # Test image validation
        corrupted, valid = validator.validate_images()
        assert len(valid) > 0, "Should find valid images"
        assert len(corrupted) == 0, "Should not find corrupted images in test data"
        
        print(" Data validation test passed")