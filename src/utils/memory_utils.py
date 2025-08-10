import psutil
import gc
import torch
import numpy as np
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)

def get_memory_usage():
    """Get current memory usage in MB"""
    process = psutil.Process()
    return process.memory_info().rss / 1024 / 1024

def optimize_memory():
    """Optimize memory usage"""
    initial_memory = get_memory_usage()
    
    # Force garbage collection
    gc.collect()
    
    # Clear PyTorch cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    final_memory = get_memory_usage()
    logger.info(f"Memory optimized: {initial_memory:.1f}MB -> {final_memory:.1f}MB")
    
    return final_memory

def calculate_tensor_memory(tensor):
    """Calculate memory usage of a tensor in MB"""
    if hasattr(tensor, 'numel'):
        return tensor.numel() * tensor.element_size() / (1024 * 1024)
    return 0

def memory_profiler(func):
    """Decorator to profile memory usage of functions"""
    def wrapper(*args, **kwargs):
        initial_memory = get_memory_usage()
        result = func(*args, **kwargs)
        final_memory = get_memory_usage()
        
        logger.debug(f"{func.__name__} memory usage: "
                    f"{initial_memory:.1f}MB -> {final_memory:.1f}MB "
                    f"(delta: {final_memory - initial_memory:+.1f}MB)")
        
        return result
    return wrapper

class MemoryMonitor:
    def __init__(self, max_memory_gb=8):
        self.max_memory_gb = max_memory_gb
        self.memory_history = []
    
    def check_memory(self):
        """Check if memory usage is within limits"""
        current_memory = get_memory_usage()
        self.memory_history.append(current_memory)
        
        if current_memory > self.max_memory_gb * 1024 * 0.9:  # 90% threshold
            logger.warning(f"High memory usage: {current_memory:.1f}MB")
            return False
        return True
    
    def get_memory_stats(self):
        """Get memory usage statistics"""
        if not self.memory_history:
            return {}
        
        return {
            'current': self.memory_history[-1],
            'max': max(self.memory_history),
            'min': min(self.memory_history),
            'avg': np.mean(self.memory_history),
            'std': np.std(self.memory_history)
        }