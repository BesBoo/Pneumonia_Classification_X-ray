import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
import yaml
import psutil
import time
from pathlib import Path
import logging
import gc
import numpy as np
from typing import Dict, Tuple, Optional
import matplotlib.pyplot as plt
import json
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from concurrent.futures import ThreadPoolExecutor

from src.datasets.medical_dataset import ChestXrayDataset, create_dataset_from_split
from src.augmentation import MedicalAugmentation

class MedicalDataPipeline:
    def __init__(self, config_path, aug_config_path=None):
        # Load cấu hình pipeline
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.cpu_config = self.config['pipeline']['cpu_settings']
        self.memory_config = self.config['pipeline']['memory']
        self.data_config = self.config['pipeline']['data_loading']
        self.balance_config = self.config['pipeline']['class_balance']
        self.monitor_config = self.config['pipeline']['monitoring']

        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

        # Khởi tạo augmentation với file cấu hình augmentation
        self.augmenter = MedicalAugmentation(config_path=aug_config_path or "src/config/augmentation_config.yaml")

        # Performance monitoring
        self.batch_times = []
        self.memory_usage = []

        # Memory mapping support
        self.memory_mapped_files = {}

        
    def setup_memory_mapping(self, file_paths):
        """Setup memory mapping for large files"""
        self.logger.info("Setting up memory mapping for large files...")
        
        for file_path in file_paths:
            try:
                # Only map files larger than 10MB
                file_size = os.path.getsize(file_path)
                if file_size > 10 * 1024 * 1024:  # 10MB
                    with open(file_path, 'rb') as f:
                        self.memory_mapped_files[file_path] = f.read()
            except Exception as e:
                self.logger.warning(f"Failed to memory map {file_path}: {e}")
    
    def create_dataloaders(self, 
                          splits_file: str = "data/splits/splits.json",
                          inventory_file: str = "data/splits/file_inventory.csv") -> Dict[str, DataLoader]:
        """Create DataLoaders for train/val/test splits"""
        
        dataloaders = {}
        
        # Create datasets
        datasets = {}
        for split in ['train', 'val', 'test']:
            transform = self.augmenter.get_transform(split)
            
            datasets[split] = create_dataset_from_split(
                split_file=splits_file,
                inventory_file=inventory_file,
                split_name=split,
                transform=transform,
                cache_images=self.memory_config['cache_preprocessed']
            )
            
            self.logger.info(f"{split} dataset: {len(datasets[split])} samples")
        
        # Setup memory mapping if enabled
        if self.memory_config.get('use_memory_mapping', False):
            all_files = []
            for dataset in datasets.values():
                all_files.extend(dataset.file_paths)
            self.setup_memory_mapping(list(set(all_files)))
        
        # Create samplers for class imbalance
        train_sampler = None
        if self.balance_config['method'] == 'weighted_sampling':
            sample_weights = datasets['train'].get_sample_weights()
            train_sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True
            )
            self.logger.info("Using weighted sampling for class balance")
        
        # Calculate optimal batch size based on memory
        train_batch_size = self._calculate_optimal_batch_size(datasets['train'])
        val_batch_size = min(train_batch_size * 2, self.cpu_config['batch_size_val'])
        
        # Create DataLoaders
        dataloaders['train'] = DataLoader(
            datasets['train'],
            batch_size=train_batch_size,
            shuffle=(train_sampler is None and self.data_config['shuffle_train']),
            sampler=train_sampler,
            num_workers=self.cpu_config['num_workers'],
            pin_memory=self.cpu_config['pin_memory'],
            drop_last=self.data_config['drop_last'],
            timeout=self.data_config['timeout'],
            prefetch_factor=self.cpu_config.get('prefetch_factor', 2),
            persistent_workers=self.cpu_config.get('persistent_workers', True),
            worker_init_fn=self._worker_init_fn
        )
        
        for split in ['val', 'test']:
            dataloaders[split] = DataLoader(
                datasets[split],
                batch_size=val_batch_size,
                shuffle=False,
                num_workers=max(1, self.cpu_config['num_workers'] // 2),
                pin_memory=self.cpu_config['pin_memory'],
                timeout=self.data_config['timeout'],
                prefetch_factor=self.cpu_config.get('prefetch_factor', 2),
                persistent_workers=self.cpu_config.get('persistent_workers', True),
                worker_init_fn=self._worker_init_fn
            )
        
        self.logger.info("DataLoaders created successfully")
        return dataloaders
    
    def _worker_init_fn(self, worker_id):
        """Initialize worker processes"""
        # Set different random seed for each worker
        np.random.seed(np.random.get_state()[1][0] + worker_id)
        
        # Setup worker-specific optimizations
        torch.set_num_threads(1)  # Avoid thread conflicts
    
    def _calculate_optimal_batch_size(self, dataset, max_memory_gb=None):
        """Calculate optimal batch size based on available memory"""
        if max_memory_gb is None:
            max_memory_gb = self.memory_config['max_memory_gb']
        
        # Estimate memory per sample (rough calculation)
        sample_image, _ = dataset[0]
        if hasattr(sample_image, 'numel'):
            sample_memory_mb = sample_image.numel() * 4 / (1024 * 1024)  # 4 bytes per float32
        else:
            sample_memory_mb = 224 * 224 * 3 * 4 / (1024 * 1024)  # Default estimate
        
        # Calculate batch size (reserve 50% memory for other operations)
        available_memory_mb = max_memory_gb * 1024 * 0.5
        optimal_batch_size = int(available_memory_mb / sample_memory_mb)
        
        # Clamp to reasonable range
        optimal_batch_size = max(1, min(optimal_batch_size, self.cpu_config['batch_size_train']))
        
        self.logger.info(f"Calculated optimal batch size: {optimal_batch_size} "
                        f"(estimated {sample_memory_mb:.1f}MB per sample)")
        
        return optimal_batch_size
    
    def optimize_memory_usage(self, force_gc=False):
        """Optimize memory usage"""
        current_memory = psutil.Process().memory_info().rss / 1024 / 1024
        
        if force_gc or current_memory > self.memory_config['max_memory_gb'] * 1024 * 0.8:
            self.logger.info(f"Optimizing memory usage (current: {current_memory:.1f}MB)")
            
            # Force garbage collection
            gc.collect()
            
            # Clear PyTorch cache if available
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Clear memory mapped files if memory is still high
            if current_memory > self.memory_config['max_memory_gb'] * 1024 * 0.9:
                self.memory_mapped_files.clear()
                gc.collect()
            
            new_memory = psutil.Process().memory_info().rss / 1024 / 1024
            self.logger.info(f"Memory optimized: {current_memory:.1f}MB -> {new_memory:.1f}MB")
    
    def handle_class_imbalance(self, datasets):
        """Handle class imbalance with various strategies"""
        train_dataset = datasets['train']
        class_weights = train_dataset.get_class_weights()
        
        self.logger.info("Class distribution analysis:")
        for i, weight in class_weights.items():
            class_name = train_dataset.class_names[i]
            count = sum(1 for label in train_dataset.labels if label == i)
            self.logger.info(f"  {class_name}: {count} samples, weight: {weight:.3f}")
        
        if self.balance_config['method'] == 'class_weights':
            return torch.FloatTensor(list(class_weights.values()))
        elif self.balance_config['method'] == 'weighted_sampling':
            return train_dataset.get_sample_weights()
        else:
            return None
    
    def setup_distributed_training(self, rank=0, world_size=1):
        """Setup for distributed training (if needed)"""
        if world_size > 1:
            self.logger.info(f"Setting up distributed training: rank {rank}/{world_size}")
            
            # Initialize process group
            torch.distributed.init_process_group(
                backend='nccl' if torch.cuda.is_available() else 'gloo',
                rank=rank,
                world_size=world_size
            )
            
            # Adjust batch size for distributed training
            self.cpu_config['batch_size_train'] //= world_size
            self.cpu_config['batch_size_val'] //= world_size
            
            self.logger.info(f"Adjusted batch sizes for distributed training")
    
    def create_prefetch_generator(self, dataloader, buffer_size=2):
        """Create prefetch generator for better performance"""
        from queue import Queue
        from threading import Thread
        
        def producer():
            for batch in dataloader:
                queue.put(batch)
            queue.put(None)  # Signal end
        
        queue = Queue(buffer_size)
        thread = Thread(target=producer)
        thread.daemon = True
        thread.start()
        
        while True:
            batch = queue.get()
            if batch is None:
                break
            yield batch
    
    def monitor_memory_usage(self):
        """Monitor current memory usage"""
        process = psutil.Process()
        memory_info = process.memory_info()
        memory_mb = memory_info.rss / 1024 / 1024
        
        if self.monitor_config['log_memory_usage']:
            self.memory_usage.append(memory_mb)
        
        # Check if approaching memory limit
        if memory_mb > self.memory_config['max_memory_gb'] * 1024 * 0.8:
            self.logger.warning(f"High memory usage: {memory_mb:.1f}MB")
            return True
        
        return False
    
    def benchmark_dataloader(self, dataloader, num_batches=10, split_name="train"):
        """Benchmark DataLoader performance"""
        self.logger.info(f"Benchmarking {split_name} DataLoader...")
        
        times = []
        memory_usage = []
        
        for i, (images, labels) in enumerate(dataloader):
            if i >= num_batches:
                break
            
            start_time = time.time()
            
            # Simulate some processing
            batch_size = images.shape[0]
            image_shape = images.shape[1:]
            
            end_time = time.time()
            batch_time = end_time - start_time
            times.append(batch_time)
            
            # Monitor memory
            current_memory = psutil.Process().memory_info().rss / 1024 / 1024
            memory_usage.append(current_memory)
            
            if self.monitor_config['log_loading_time']:
                self.logger.info(f"Batch {i+1}: {batch_time:.3f}s, "
                               f"Shape: {image_shape}, Size: {batch_size}, "
                               f"Memory: {current_memory:.1f}MB")
        
        # Calculate statistics
        stats = {
            'avg_batch_time': np.mean(times),
            'std_batch_time': np.std(times),
            'min_batch_time': np.min(times),
            'max_batch_time': np.max(times),
            'avg_memory_mb': np.mean(memory_usage),
            'max_memory_mb': np.max(memory_usage),
            'samples_per_second': dataloader.batch_size / np.mean(times)
        }
        
        self.logger.info(f"{split_name} DataLoader Performance:")
        self.logger.info(f"  Avg batch time: {stats['avg_batch_time']:.3f}s")
        self.logger.info(f"  Samples/second: {stats['samples_per_second']:.1f}")
        self.logger.info(f"  Memory usage: {stats['avg_memory_mb']:.1f}MB (max: {stats['max_memory_mb']:.1f}MB)")
        
        return stats
    
    def save_sample_batch(self, dataloader, save_path="reports/sample_batch.png", 
                         num_samples=8):
        """Save visualization of sample batch"""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Get a batch
        images, labels = next(iter(dataloader))
        
        # Convert tensor to numpy for visualization
        def tensor_to_numpy(tensor):
            if tensor.shape[0] == 3:  # CHW format
                tensor = tensor.permute(1, 2, 0)  # Convert to HWC
            
            # Denormalize if needed (assuming ImageNet normalization)
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            
            tensor = tensor * std + mean
            tensor = np.clip(tensor, 0, 1)
            return tensor.numpy()
        
        # Create visualization
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.flatten()
        
        class_names = ['NORMAL', 'PNEUMONIA']
        
        for i in range(min(num_samples, len(images))):
            image = tensor_to_numpy(images[i])
            label = labels[i].item()
            
            axes[i].imshow(image, cmap='gray' if len(image.shape) == 2 else None)
            axes[i].set_title(f'{class_names[label]}')
            axes[i].axis('off')
        
        # Hide unused subplots
        for i in range(num_samples, len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Sample batch saved to {save_path}")
    
    def create_pipeline_report(self, dataloaders, save_path="reports/pipeline_report.json"):
        """Create comprehensive pipeline performance report"""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        report = {
            'pipeline_config': self.config,
            'system_info': {
                'cpu_count': psutil.cpu_count(),
                'memory_gb': psutil.virtual_memory().total / (1024**3),
                'python_version': torch.__version__
            },
            'dataset_stats': {},
            'performance_benchmarks': {}
        }
        
        # Benchmark each dataloader
        for split_name, dataloader in dataloaders.items():
            self.logger.info(f"Benchmarking {split_name} dataloader...")
            
            # Dataset statistics
            dataset = dataloader.dataset
            report['dataset_stats'][split_name] = {
                'num_samples': len(dataset),
                'batch_size': dataloader.batch_size,
                'num_batches': len(dataloader),
                'class_distribution': {}
            }
            
            # Class distribution
            from collections import Counter
            class_counts = Counter(dataset.targets)
            for class_idx, count in class_counts.items():
                class_name = dataset.classes[class_idx]
                report['dataset_stats'][split_name]['class_distribution'][class_name] = count
            
            # Performance benchmark
            benchmark_stats = self.benchmark_dataloader(dataloader, num_batches=5, split_name=split_name)
            report['performance_benchmarks'][split_name] = benchmark_stats
        
        # Save report
        with open(save_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        self.logger.info(f"Pipeline report saved to {save_path}")
        return report
