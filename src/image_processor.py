import cv2
import numpy as np
import yaml
from pathlib import Path
import json
from tqdm import tqdm
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import os

class ImageProcessor:
    def __init__(self, config_path="src/config/preprocessing_config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.img_config = self.config['image_processing']
        self.cpu_config = self.config['cpu_optimization']
        
    def calculate_dataset_stats(self, dataset_path):
        """Tính mean và std của dataset"""
        print("Calculating dataset statistics...")
        
        pixel_sum = np.zeros(3)
        pixel_squared_sum = np.zeros(3)
        total_pixels = 0
        
        for split in ['train', 'test']:
            for class_name in ['NORMAL', 'PNEUMONIA']:
                folder_path = Path(dataset_path) / split / class_name
                if not folder_path.exists():
                    continue
                
                for img_path in tqdm(list(folder_path.glob("*")), 
                                   desc=f"Processing {split}/{class_name}"):
                    img = cv2.imread(str(img_path))
                    if img is not None:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        img = img.astype(np.float32) / 255.0
                        
                        pixel_sum += img.mean(axis=(0,1))
                        pixel_squared_sum += (img**2).mean(axis=(0,1))
                        total_pixels += 1
        
        mean = pixel_sum / total_pixels
        std = np.sqrt(pixel_squared_sum / total_pixels - mean**2)
        
        return mean.tolist(), std.tolist()
    
    def resize_image(self, image, target_size, maintain_aspect=True):
        """Resize image với options"""
        h, w = image.shape[:2]
        
        if maintain_aspect:
            # Calculate scaling factor
            scale = min(target_size / w, target_size / h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            
            # Resize image
            if self.img_config['resize_method'] == 'bicubic':
                resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            else:
                resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            
            # Add padding to make it square
            delta_w = target_size - new_w
            delta_h = target_size - new_h
            top, bottom = delta_h // 2, delta_h - (delta_h // 2)
            left, right = delta_w // 2, delta_w - (delta_w // 2)
            
            color = self.img_config['padding_color']
            padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                      cv2.BORDER_CONSTANT, value=color)
            return padded
        else:
            # Direct resize
            if self.img_config['resize_method'] == 'bicubic':
                return cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
            else:
                return cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    
    def normalize_image(self, image, method='imagenet'):
        """Normalize image với different methods"""
        image = image.astype(np.float32) / 255.0
        
        if method == 'imagenet':
            mean = np.array(self.img_config['normalization_methods']['imagenet']['mean'])
            std = np.array(self.img_config['normalization_methods']['imagenet']['std'])
            return (image - mean) / std
        
        elif method == 'minmax':
            return image  # Already 0-1
        
        elif method == 'custom':
            # Use calculated dataset stats
            mean = np.array(self.dataset_mean)
            std = np.array(self.dataset_std)
            return (image - mean) / std
        
        return image
    
    def process_single_image(self, args):
        """Process single image - for multiprocessing"""
        img_path, output_path, target_size, norm_method = args
        
        try:
            # Read image
            img = cv2.imread(str(img_path))
            if img is None:
                return False, f"Cannot read {img_path}"
            
            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Resize
            img_resized = self.resize_image(img, target_size)
            
            # Normalize
            img_normalized = self.normalize_image(img_resized, norm_method)
            
            # Convert back to uint8 for storage (if needed)
            if norm_method == 'minmax':
                img_to_save = (img_normalized * 255).astype(np.uint8)
            else:
                # For imagenet/custom normalization, we'll save as float32
                img_to_save = img_normalized
            
            # Create output directory
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Save processed image
            if norm_method in ['imagenet', 'custom']:
                np.save(str(output_path).replace('.jpg', '.npy'), img_to_save)
            else:
                cv2.imwrite(str(output_path), cv2.cvtColor(img_to_save, cv2.COLOR_RGB2BGR))
            
            return True, None
            
        except Exception as e:
            return False, f"Error processing {img_path}: {str(e)}"
    
    def process_dataset(self, input_path, output_path, target_size=224, norm_method='imagenet'):
        """Process entire dataset với multiprocessing"""
        input_path = Path(input_path)
        output_path = Path(output_path)
        
        # Calculate dataset stats if using custom normalization
        if norm_method == 'custom':
            self.dataset_mean, self.dataset_std = self.calculate_dataset_stats(input_path)
        
        # Prepare processing tasks
        tasks = []
        metadata = {'processed_files': [], 'failed_files': [], 'config': self.config}
        
        for split in ['train', 'test']:
            for class_name in ['NORMAL', 'PNEUMONIA']:
                input_folder = input_path / split / class_name
                output_folder = output_path / f"{split}_{target_size}x{target_size}" / class_name
                
                if not input_folder.exists():
                    continue
                
                for img_path in input_folder.glob("*"):
                    if img_path.is_file():
                        output_file = output_folder / img_path.name
                        tasks.append((img_path, output_file, target_size, norm_method))
        
        print(f"Processing {len(tasks)} images with {self.cpu_config['num_workers']} workers...")
        
        # Process with multiprocessing
        successful = 0
        failed = 0
        
        with ProcessPoolExecutor(max_workers=self.cpu_config['num_workers']) as executor:
            results = list(tqdm(
                executor.map(self.process_single_image, tasks),
                total=len(tasks),
                desc="Processing images"
            ))
        
        # Collect results
        for i, (success, error) in enumerate(results):
            if success:
                successful += 1
                metadata['processed_files'].append(str(tasks[i][0]))
            else:
                failed += 1
                metadata['failed_files'].append(error)
        
        # Save metadata
        metadata['stats'] = {
            'total_processed': successful,
            'failed': failed,
            'target_size': target_size,
            'normalization': norm_method
        }
        
        if norm_method == 'custom':
            metadata['dataset_stats'] = {
                'mean': self.dataset_mean,
                'std': self.dataset_std
            }
        
        with open(output_path / 'processing_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Processing completed: {successful} successful, {failed} failed")
        return metadata

# Usage script
if __name__ == "__main__":
    processor = ImageProcessor()
    
    # Process for different sizes
    for size in [224, 256]:
        print(f"\nProcessing images to {size}x{size}...")
        metadata = processor.process_dataset(
            input_path="data/chest_xray",
            output_path="data/processed",
            target_size=size,
            norm_method='imagenet'
        )