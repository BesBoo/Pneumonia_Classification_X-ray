import pytest
import numpy as np
import torch
import cv2
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.augmentation import MedicalAugmentation

class TestAugmentation:
    
    def test_augmentation_pipeline(self):
        """Test augmentation pipeline functionality"""
        augmenter = MedicalAugmentation()
        
        # Create test image
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        # Test train transform
        train_transform = augmenter.get_transform('train')
        result = train_transform(image=img)
        
        assert 'image' in result, "Transform should return dict with 'image' key"
        assert isinstance(result['image'], torch.Tensor), "Should return tensor"
        assert result['image'].shape == (3, 224, 224), "Should be CHW format"
        
        # Test val transform
        val_transform = augmenter.get_transform('val')
        val_result = val_transform(image=img)
        
        assert isinstance(val_result['image'], torch.Tensor), "Should return tensor"
        
        print(" Augmentation pipeline test passed")
    
    def test_augmentation_consistency(self):
        """Test that augmentations are applied consistently"""
        augmenter = MedicalAugmentation()
        
        # Create test image
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        # Apply augmentation multiple times
        results = []
        for i in range(10):
            transform = augmenter.get_transform('train')
            result = transform(image=img)
            results.append(result['image'])
        
        # Results should be different (due to randomness)
        differences = []
        for i in range(1, len(results)):
            diff = torch.abs(results[i] - results[0]).mean().item()
            differences.append(diff)
        
        avg_difference = np.mean(differences)
        assert avg_difference > 0.01, f"Augmentations should create variation: {avg_difference}"
        
        print(" Augmentation consistency test passed")
    
    def test_test_time_augmentation(self):
        """Test test-time augmentation"""
        augmenter = MedicalAugmentation()
        
        # Create test image
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        # Apply TTA
        tta_images = augmenter.test_time_augmentation(img, n_augmentations=5)
        
        assert len(tta_images) == 5, "Should return requested number of augmentations"
        
        for tta_img in tta_images:
            assert isinstance(tta_img, torch.Tensor), "TTA should return tensors"
            assert tta_img.shape == (3, 224, 224), "Should maintain shape"
        
        print(" Test-time augmentation test passed")
    
    def test_medical_appropriateness(self):
        """Test that augmentations are appropriate for medical images"""
        augmenter = MedicalAugmentation()
        
        # Create test chest X-ray like image (single channel, repeated to 3)
        chest_xray = np.random.randint(100, 200, (224, 224), dtype=np.uint8)
        chest_xray_rgb = cv2.cvtColor(chest_xray, cv2.COLOR_GRAY2RGB)
        
        # Apply train augmentation
        transform = augmenter.get_transform('train')
        
        # Test multiple times to ensure no extreme transformations
        for i in range(20):
            result = transform(image=chest_xray_rgb)['image']
            
            # Check that values are still reasonable after augmentation
            mean_val = result.mean().item()
            assert -5 < mean_val < 5, f"Augmented values too extreme: {mean_val}"
            
            # Check that structure is preserved (no extreme distortions)
            assert not torch.isnan(result).any(), "Should not contain NaN values"
            assert not torch.isinf(result).any(), "Should not contain infinite values"
        
        print(" Medical appropriateness test passed")