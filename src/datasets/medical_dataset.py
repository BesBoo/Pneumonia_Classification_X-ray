import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import json
import time
import gc
from typing import Dict, Tuple, Optional, List
import logging

class ChestXrayDataset(Dataset):
    def __init__(self, 
                 file_paths: List[str],
                 labels: List[int],
                 transform=None,
                 class_names=['NORMAL', 'PNEUMONIA'],
                 cache_images=False):
        
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform
        self.class_names = class_names
        self.cache_images = cache_images
        
        # Image cache
        self._image_cache = {} if cache_images else None
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
    def __len__(self):
        return len(self.file_paths)
    
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        # Load image
        img_path = self.file_paths[idx]
        label = self.labels[idx]
        
        # Check cache first
        if self.cache_images and img_path in self._image_cache:
            image = self._image_cache[img_path]
        else:
            try:
                # Load image
                image = cv2.imread(img_path)
                if image is None:
                    raise ValueError(f"Cannot load image: {img_path}")
                
                # Convert BGR to RGB
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                # Cache if enabled
                if self.cache_images:
                    self._image_cache[img_path] = image
                    
            except Exception as e:
                self.logger.error(f"Error loading image {img_path}: {str(e)}")
                # Return black image as fallback
                image = np.zeros((224, 224, 3), dtype=np.uint8)
        
        # Apply transforms
        if self.transform:
            try:
                if hasattr(self.transform, '__call__'):
                    # Albumentations transform
                    transformed = self.transform(image=image)
                    image = transformed['image']
                else:
                    # PyTorch transforms
                    image = self.transform(image)
            except Exception as e:
                self.logger.error(f"Error applying transform: {str(e)}")
                # Return normalized tensor as fallback
                image = torch.FloatTensor(image).permute(2, 0, 1) / 255.0
        
        return image, torch.tensor(label, dtype=torch.long)
    
    def get_class_weights(self):
        """Calculate class weights for imbalanced dataset"""
        from collections import Counter
        class_counts = Counter(self.labels)
        total_samples = len(self.labels)
        
        weights = {}
        for class_idx, count in class_counts.items():
            weights[class_idx] = total_samples / (len(class_counts) * count)
        
        return weights
    
    def get_sample_weights(self):
        """Get sample weights for WeightedRandomSampler"""
        class_weights = self.get_class_weights()
        sample_weights = [class_weights[label] for label in self.labels]
        return torch.DoubleTensor(sample_weights)

def create_dataset_from_split(split_file: str, 
                            inventory_file: str,
                            split_name: str,
                            transform=None,
                            cache_images=False):
    """Create dataset from split file"""
    
    # Load split indices
    with open(split_file, 'r') as f:
        splits = json.load(f)
    
    indices = splits[f'{split_name}_indices']
    
    # Load file inventory
    df = pd.read_csv(inventory_file)
    
    # Get files and labels for this split
    split_df = df.iloc[indices]
    file_paths = split_df['file_path'].tolist()
    labels = split_df['class_numeric'].tolist()
    
    return ChestXrayDataset(
        file_paths=file_paths,
        labels=labels,
        transform=transform,
        cache_images=cache_images
    )