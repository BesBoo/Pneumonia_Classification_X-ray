import cv2
import numpy as np
import yaml
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt
from typing import Dict, Any, Tuple, List
import random
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

class MedicalAugmentation:
    def __init__(self, config_path="src/config/augmentation_config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.aug_config = self.config['augmentation']
        self.cpu_config = self.config['cpu_settings']
        
        # Create augmentation pipeline
        self.train_transform = self._create_train_transform()
        self.val_transform = self._create_val_transform()
        self.test_transform = self._create_test_transform()
    
    def _create_train_transform(self):
        """Tạo training augmentation pipeline"""
        transforms = []
        
        # Geometric augmentations
        if self.aug_config['rotation']['enabled']:
            transforms.append(A.Rotate(
                limit=self.aug_config['rotation']['angle_range'],
                p=self.aug_config['rotation']['probability'],
                border_mode=cv2.BORDER_CONSTANT,
                fill=0 
            ))
        
        if self.aug_config['horizontal_flip']['enabled']:
            transforms.append(A.HorizontalFlip(
                p=self.aug_config['horizontal_flip']['probability']
            ))
        
        if self.aug_config['zoom']['enabled']:
            zoom_range = self.aug_config['zoom']['zoom_range']
            transforms.append(A.RandomScale(
                scale_limit=[zoom_range[0]-1, zoom_range[1]-1],
                p=self.aug_config['zoom']['probability']
            ))
        
        if self.aug_config['translation']['enabled']:
            transforms.append(A.ShiftScaleRotate(
                shift_limit_x=self.aug_config['translation']['width_shift_range'],
                shift_limit_y=self.aug_config['translation']['height_shift_range'],
                scale_limit=0,
                rotate_limit=0,
                p=self.aug_config['translation']['probability'],
                border_mode=cv2.BORDER_CONSTANT,
                fill=0
            ))
        
        # Intensity augmentations
        if self.aug_config['brightness']['enabled']:
            brightness_range = self.aug_config['brightness']['brightness_range']
            transforms.append(A.RandomBrightnessContrast(
                brightness_limit=[brightness_range[0]-1, brightness_range[1]-1],
                contrast_limit=0,
                p=self.aug_config['brightness']['probability']
            ))
        
        if self.aug_config['contrast']['enabled']:
            contrast_range = self.aug_config['contrast']['contrast_range']
            transforms.append(A.RandomBrightnessContrast(
                brightness_limit=0,
                contrast_limit=[contrast_range[0]-1, contrast_range[1]-1],
                p=self.aug_config['contrast']['probability']
            ))
        
        if self.aug_config['gamma_correction']['enabled']:
            gamma_range = self.aug_config['gamma_correction']['gamma_range']
            transforms.append(A.RandomGamma(
                gamma_limit=gamma_range,
                p=self.aug_config['gamma_correction']['probability']
            ))
        
        if self.aug_config['gaussian_noise']['enabled']:
            transforms.append(A.GaussNoise(
            var_limit=(self.aug_config['gaussian_noise']['noise_std'] * 255) ** 2,
            p=self.aug_config['gaussian_noise']['probability']
        ))

        
        # Advanced augmentations
        transforms.append(A.CoarseDropout(
            max_holes=self.aug_config['cutout']['max_holes'],
            max_height=self.aug_config['cutout']['max_size'],
            max_width=self.aug_config['cutout']['max_size'],
            min_height=self.aug_config['cutout']['max_size'] // 2,
            min_width=self.aug_config['cutout']['max_size'] // 2,
            mask_fill_value=0,
            p=self.aug_config['cutout']['probability']
        ))

        
        # Always normalize at the end
        transforms.extend([
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        return A.Compose(transforms)
    
    def _create_val_transform(self):
        """Validation transform - only normalization"""
        return A.Compose([
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    
    def _create_test_transform(self):
        """Test transform - same as validation"""
        return self._create_val_transform()
    
    def get_transform(self, split='train'):
        """Get appropriate transform for split"""
        if split == 'train':
            return self.train_transform
        elif split == 'val' or split == 'validation':
            return self.val_transform
        elif split == 'test':
            return self.test_transform
        else:
            raise ValueError(f"Unknown split: {split}")
    
    def test_time_augmentation(self, image, n_augmentations=5):
        """Test-time augmentation để improve predictions"""
        # Create lighter augmentation for TTA
        tta_transform = A.Compose([
            A.Rotate(limit=5, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        augmented_images = []
        
        # Original image
        original = self.test_transform(image=image)['image']
        augmented_images.append(original)
        
        # Augmented versions
        for _ in range(n_augmentations - 1):
            aug_image = tta_transform(image=image)['image']
            augmented_images.append(aug_image)
        
        return augmented_images
    
    def validate_augmentation(self, image, save_path=None):
        """Validate rằng augmentation không làm hỏng medical image"""
        if isinstance(image, str):
            image = cv2.imread(image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply multiple augmentations
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.flatten()
        
        # Original
        axes[0].imshow(image)
        axes[0].set_title('Original')
        axes[0].axis('off')
        
        # Apply different augmentations
        aug_names = ['Rotation', 'Brightness', 'Contrast', 'Noise', 'Flip', 'Zoom', 'Combined']
        
        for i, aug_name in enumerate(aug_names, 1):
            if aug_name == 'Rotation':
                transform = A.Compose([A.Rotate(limit=15, p=1.0)])
            elif aug_name == 'Brightness':
                transform = A.Compose([A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0, p=1.0)])
            elif aug_name == 'Contrast':
                transform = A.Compose([A.RandomBrightnessContrast(brightness_limit=0, contrast_limit=0.2, p=1.0)])
            elif aug_name == 'Noise':
                transform = A.Compose([A.GaussNoise(var_limit=(0, 0.01*255**2), p=1.0)])
            elif aug_name == 'Flip':
                transform = A.Compose([A.HorizontalFlip(p=1.0)])
            elif aug_name == 'Zoom':
                transform = A.Compose([A.RandomScale(scale_limit=[0.1, 0.1], p=1.0)])
            else:  # Combined
                transform = self.train_transform
            
            # Apply transform (remove normalization for visualization)
            if aug_name == 'Combined':
                # Create version without normalization for viz
                viz_transforms = []
                for t in self.train_transform.transforms:
                    if not isinstance(t, (A.Normalize, ToTensorV2)):
                        viz_transforms.append(t)
                transform = A.Compose(viz_transforms)
            
            aug_image = transform(image=image)['image']
            
            # Handle tensor output
            if hasattr(aug_image, 'numpy'):
                aug_image = aug_image.numpy()
                if aug_image.shape[0] == 3:  # CHW to HWC
                    aug_image = aug_image.transpose(1, 2, 0)
            
            # Ensure proper range for display
            if aug_image.max() <= 1.0:
                aug_image = (aug_image * 255).astype(np.uint8)
            
            axes[i].imshow(aug_image)
            axes[i].set_title(aug_name)
            axes[i].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Augmentation validation saved to {save_path}")
        
        plt.show()
        
        return True
    
    def benchmark_augmentation_speed(self, image, n_iterations=100):
        """Benchmark augmentation speed trên CPU"""
        import time
        
        if isinstance(image, str):
            image = cv2.imread(image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Test different transform complexities
        transforms_to_test = {
            'No augmentation': self.val_transform,
            'Light augmentation': A.Compose([
                A.Rotate(limit=10, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ]),
            'Full augmentation': self.train_transform
        }
        
        results = {}
        
        for name, transform in transforms_to_test.items():
            start_time = time.time()
            
            for _ in range(n_iterations):
                _ = transform(image=image)
            
            end_time = time.time()
            avg_time = (end_time - start_time) / n_iterations
            results[name] = avg_time
            
            print(f"{name}: {avg_time*1000:.2f}ms per image")
        
        return results

# Usage and utility functions
def create_augmentation_samples(dataset_path, output_path, n_samples=10):
    """Tạo sample augmented images để review"""
    from src.data_splitter import MedicalDataSplitter
    
    # Load dataset info
    splitter = MedicalDataSplitter(dataset_path)
    df = splitter.create_file_inventory()
    
    # Initialize augmentation
    augmenter = MedicalAugmentation()
    
    # Create output directory
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Sample images from each class
    normal_files = df[df['class'] == 'NORMAL']['file_path'].sample(n_samples//2).tolist()
    pneumonia_files = df[df['class'] == 'PNEUMONIA']['file_path'].sample(n_samples//2).tolist()
    
    sample_files = normal_files + pneumonia_files
    
    for i, file_path in enumerate(sample_files):
        print(f"Processing sample {i+1}/{len(sample_files)}")
        
        # Load image
        image = cv2.imread(file_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Create validation plot
        class_name = "NORMAL" if "NORMAL" in file_path else "PNEUMONIA"
        save_path = output_path / f"augmentation_sample_{i+1}_{class_name}.png"
        
        augmenter.validate_augmentation(image, save_path)

if __name__ == "__main__":
    # Test augmentation
    augmenter = MedicalAugmentation()
    
    # Create sample augmentations
    create_augmentation_samples(
        dataset_path="data/chest_xray",
        output_path="reports/augmentation_samples",
        n_samples=6
    )
    
    print("Augmentation setup completed!")