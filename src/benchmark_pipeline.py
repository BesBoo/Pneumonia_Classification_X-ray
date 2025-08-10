import time
import psutil
import torch
import numpy as np
from pathlib import Path
import json
import matplotlib.pyplot as plt
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.data_pipeline import MedicalDataPipeline

class PipelineBenchmark:
    def __init__(self, config_path=None):
        self.pipeline = MedicalDataPipeline(config_path)
        self.results = {}
    
    def benchmark_full_pipeline(self, num_epochs=3):
        """Benchmark complete pipeline performance"""
        print("Starting full pipeline benchmark...")
        
        # Create dataloaders
        dataloaders = self.pipeline.create_dataloaders()
        
        # Benchmark each component
        self.results['dataloader_stats'] = {}
        self.results['memory_usage'] = []
        self.results['timing'] = {}
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            
            # Benchmark training dataloader
            train_times = []
            memory_usage = []
            
            for batch_idx, (images, labels) in enumerate(dataloaders['train']):
                batch_start = time.time()
                
                # Simulate processing
                _ = images.mean()
                _ = labels.sum()
                
                batch_time = time.time() - batch_start
                train_times.append(batch_time)
                
                # Monitor memory
                current_memory = psutil.Process().memory_info().rss / 1024 / 1024
                memory_usage.append(current_memory)
                
                if batch_idx >= 20:  # Limit for benchmarking
                    break
            
            epoch_time = time.time() - epoch_start
            
            print(f"Epoch {epoch + 1}: {epoch_time:.2f}s, "
                  f"Avg batch: {np.mean(train_times):.3f}s, "
                  f"Memory: {np.mean(memory_usage):.1f}MB")
        
        total_time = time.time() - start_time
        
        self.results['timing']['total_time'] = total_time
        self.results['timing']['avg_epoch_time'] = total_time / num_epochs
        self.results['timing']['avg_batch_time'] = np.mean(train_times)
        
        return self.results
    
    def save_benchmark_report(self, save_path="reports/benchmark_report.json"):
        """Save benchmark results"""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"Benchmark report saved to {save_path}")

if __name__ == "__main__":
    benchmark = PipelineBenchmark(config_path=r"D:\NCKH\Do_an\src\config\pipeline_config.yaml")
    results = benchmark.benchmark_full_pipeline()
    benchmark.save_benchmark_report()