import pytest
import torch
import numpy as np
import pandas as pd
import tempfile
import json
from pathlib import Path
import cv2
import time
import psutil

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_pipeline import MedicalDataPipeline
from src.data_splitter import MedicalDataSplitter
from src.image_processor import ImageProcessor
from src.augmentation import MedicalAugmentation

class TestDataPipeline:
    
    def test_preprocessing_correctness(self, temp_data_dir, sample_config):
        """Test preprocessing pipeline correctness"""
        # Test image processor
        processor = ImageProcessor()
        
        # Create sample image
        sample_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        
        # Test resizing
        resized = processor.resize_image(sample_img, 224, maintain_aspect=True)
        assert resized.shape == (224, 224, 3), f"Expected (224, 224, 3), got {resized.shape}"
        
        # Test normalization
        normalized = processor.normalize_image(resized, method='imagenet')
        assert normalized.dtype == np.float32, "Normalized image should be float32"
        assert -3 < normalized.mean() < 3, "Normalized values should be reasonable"
        
        print("✓ Preprocessing correctness test passed")
    
    def test_augmentation_validity(self, sample_image):
        """Test augmentation validity for medical images"""
        augmenter = MedicalAugmentation()
        
        # Test train transform
        train_transform = augmenter.get_transform('train')
        
        # Apply transform multiple times
        for i in range(10):
            try:
                result = train_transform(image=sample_image)
                assert 'image' in result, "Transform should return dict with 'image' key"
                
                img_tensor = result['image']
                assert isinstance(img_tensor, torch.Tensor), "Transform should return tensor"
                assert img_tensor.shape[0] == 3, "Should have 3 channels"
                assert img_tensor.shape[1] == img_tensor.shape[2], "Should be square"
                
                # Check value range (after ImageNet normalization)
                assert -3 < img_tensor.mean().item() < 3, "Values should be normalized"
                
            except Exception as e:
                pytest.fail(f"Augmentation failed on iteration {i}: {str(e)}")
        
        print(" Augmentation validity test passed")
    
    def test_data_loader_functionality(self, temp_data_dir, sample_config):
        """Test DataLoader functionality"""
        # Create splits first
        splitter = MedicalDataSplitter(temp_data_dir)
        df, train_idx, val_idx, test_idx, cv_folds = splitter.create_splits(
            train_size=0.6, val_size=0.2, test_size=0.2, use_patient_split=False
        )
        
        # Create temporary config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            import yaml
            yaml.dump(sample_config, f)
            config_path = f.name
        
        try:
            # Initialize pipeline
            pipeline = MedicalDataPipeline(config_path)
            
            # Create dataloaders
            dataloaders = pipeline.create_dataloaders(
                splits_file="data/splits/splits.json",
                inventory_file="data/splits/file_inventory.csv"
            )
            
            # Test each dataloader
            for split_name, dataloader in dataloaders.items():
                assert len(dataloader) > 0, f"{split_name} dataloader should not be empty"
                
                # Test one batch
                batch = next(iter(dataloader))
                images, labels = batch
                
                assert isinstance(images, torch.Tensor), "Images should be tensor"
                assert isinstance(labels, torch.Tensor), "Labels should be tensor"
                assert images.shape[0] == labels.shape[0], "Batch size should match"
                assert len(images.shape) == 4, "Images should be 4D (NCHW)"
                assert images.shape[1] == 3, "Should have 3 channels"
                
                # Check label values
                assert torch.all(labels >= 0), "Labels should be non-negative"
                assert torch.all(labels < 2), "Labels should be < 2 for binary classification"
                
            print(" DataLoader functionality test passed")
            
        finally:
            Path(config_path).unlink()  # Clean up config file
    
    def benchmark_loading_speed(self, temp_data_dir, sample_config):
        """Benchmark data loading speed"""
        # Create splits
        splitter = MedicalDataSplitter(temp_data_dir)
        df, train_idx, val_idx, test_idx, cv_folds = splitter.create_splits(
            train_size=0.6, val_size=0.2, test_size=0.2, use_patient_split=False
        )
        
        # Create temporary config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            import yaml
            yaml.dump(sample_config, f)
            config_path = f.name
        
        try:
            pipeline = MedicalDataPipeline(config_path)
            dataloaders = pipeline.create_dataloaders(
                splits_file="data/splits/splits.json",
                inventory_file="data/splits/file_inventory.csv"
            )
            
            # Benchmark train dataloader
            train_loader = dataloaders['train']
            
            # Measure loading time
            start_time = time.time()
            batch_times = []
            
            for i, (images, labels) in enumerate(train_loader):
                batch_start = time.time()
                
                # Simulate some processing
                _ = images.mean()
                _ = labels.sum()
                
                batch_time = time.time() - batch_start
                batch_times.append(batch_time)
                
                if i >= 5:  # Test 5 batches
                    break
            
            total_time = time.time() - start_time
            avg_batch_time = np.mean(batch_times)
            
            # Performance assertions
            assert avg_batch_time < 1.0, f"Batch loading too slow: {avg_batch_time:.3f}s"
            assert total_time < 10.0, f"Total loading too slow: {total_time:.3f}s"
            
            print(f" Loading speed benchmark passed: {avg_batch_time:.3f}s per batch")
            
        finally:
            Path(config_path).unlink()
    
    def test_memory_usage(self, temp_data_dir, sample_config):
        """Test memory usage patterns"""
        initial_memory = psutil.Process().memory_info().rss / 1024 / 1024
        
        # Create splits
        splitter = MedicalDataSplitter(temp_data_dir)
        df, train_idx, val_idx, test_idx, cv_folds = splitter.create_splits(
            train_size=0.6, val_size=0.2, test_size=0.2, use_patient_split=False
        )
        
        # Create temporary config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            import yaml
            yaml.dump(sample_config, f)
            config_path = f.name
        
        try:
            pipeline = MedicalDataPipeline(config_path)
            dataloaders = pipeline.create_dataloaders(
                splits_file="data/splits/splits.json",
                inventory_file="data/splits/file_inventory.csv"
            )
            
            memory_usage = []
            
            # Monitor memory during data loading
            for i, (images, labels) in enumerate(dataloaders['train']):
                current_memory = psutil.Process().memory_info().rss / 1024 / 1024
                memory_usage.append(current_memory)
                
                if i >= 10:
                    break
            
            max_memory = max(memory_usage)
            memory_increase = max_memory - initial_memory
            
            # Memory usage assertions
            assert memory_increase < 1000, f"Memory increase too high: {memory_increase:.1f}MB"
            
            # Test memory optimization
            pipeline.optimize_memory_usage(force_gc=True)
            final_memory = psutil.Process().memory_info().rss / 1024 / 1024
            
            print(f" Memory usage test passed: max increase {memory_increase:.1f}MB")
            
        finally:
            Path(config_path).unlink()
    
    def test_error_handling(self, temp_data_dir, sample_config):
        """Test error handling in pipeline"""
        # Create corrupted image file
        corrupted_dir = Path(temp_data_dir) / "train" / "NORMAL"
        corrupted_file = corrupted_dir / "corrupted.jpg"
        
        # Write invalid image data
        with open(corrupted_file, 'wb') as f:
            f.write(b"invalid image data")
        
        # Create splits
        splitter = MedicalDataSplitter(temp_data_dir)
        df, train_idx, val_idx, test_idx, cv_folds = splitter.create_splits(
            train_size=0.6, val_size=0.2, test_size=0.2, use_patient_split=False
        )
        
        # Create temporary config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            import yaml
            yaml.dump(sample_config, f)
            config_path = f.name
        
        try:
            pipeline = MedicalDataPipeline(config_path)
            dataloaders = pipeline.create_dataloaders(
                splits_file="data/splits/splits.json",
                inventory_file="data/splits/file_inventory.csv"
            )
            
            # Test that pipeline handles corrupted files gracefully
            error_count = 0
            for i, (images, labels) in enumerate(dataloaders['train']):
                if i >= 5:
                    break
            
            print("Error handling test passed")
            
        except Exception as e:
            # Should not raise unhandled exceptions
            pytest.fail(f"Pipeline should handle errors gracefully: {str(e)}")
        
        finally:
            Path(config_path).unlink()
            corrupted_file.unlink(missing_ok=True)
    
    def test_class_balance_handling(self, temp_data_dir, sample_config):
        """Test class balance handling"""
        # Create imbalanced dataset by removing some files
        normal_dir = Path(temp_data_dir) / "train" / "NORMAL"
        for img_file in list(normal_dir.glob("*.jpg"))[2:]:  # Remove 3 out of 5
            img_file.unlink()
        
        # Create splits
        splitter = MedicalDataSplitter(temp_data_dir)
        df, train_idx, val_idx, test_idx, cv_folds = splitter.create_splits(
            train_size=0.6, val_size=0.2, test_size=0.2, use_patient_split=False
        )
        
        # Create temporary config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            import yaml
            yaml.dump(sample_config, f)
            config_path = f.name
        
        try:
            pipeline = MedicalDataPipeline(config_path)
            dataloaders = pipeline.create_dataloaders(
                splits_file="data/splits/splits.json",
                inventory_file="data/splits/file_inventory.csv"
            )
            
            # Count class distribution in batches
            class_counts = {0: 0, 1: 0}
            for i, (images, labels) in enumerate(dataloaders['train']):
                for label in labels:
                    class_counts[label.item()] += 1
                
                if i >= 10:
                    break
            
            # With weighted sampling, should see more balanced distribution
            total_samples = sum(class_counts.values())
            class_0_ratio = class_counts[0] / total_samples
            class_1_ratio = class_counts[1] / total_samples
            
            # Should not be too imbalanced (within 30-70% range)
            assert 0.3 <= class_0_ratio <= 0.7, f"Class 0 ratio: {class_0_ratio:.2f}"
            assert 0.3 <= class_1_ratio <= 0.7, f"Class 1 ratio: {class_1_ratio:.2f}"
            
            print(" Class balance handling test passed")
            
        finally:
            Path(config_path).unlink()