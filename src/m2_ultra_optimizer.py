#!/usr/bin/env python3
"""
Apple M2 Ultra 优化模块 - 针对Apple Silicon的性能优化
"""

import os
import sys
import torch
import multiprocessing as mp
import psutil
import logging
import numpy as np
from typing import Dict, Any, Optional
import platform

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class M2UltraOptimizer:
    """Apple M2 Ultra 芯片优化器"""
    
    def __init__(self):
        """初始化优化器"""
        self.device_info = self._detect_hardware()
        self.optimization_settings = self._get_optimal_settings()
        
    def _detect_hardware(self) -> Dict[str, Any]:
        """检测硬件配置"""
        info = {
            'platform': platform.platform(),
            'processor': platform.processor(),
            'cpu_count': psutil.cpu_count(),
            'cpu_count_physical': psutil.cpu_count(logical=False),
            'memory_total': psutil.virtual_memory().total / (1024**3),  # GB
            'is_apple_silicon': False,
            'has_mps': False,
            'pytorch_version': torch.__version__ if torch else None
        }
        
        # 检测是否为Apple Silicon
        if platform.processor() == 'arm' or 'Apple' in platform.platform():
            info['is_apple_silicon'] = True
            
        # 检测MPS支持
        if torch and hasattr(torch.backends, 'mps'):
            info['has_mps'] = torch.backends.mps.is_available()
            
        # 检测具体芯片型号
        try:
            import subprocess
            result = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], 
                                  capture_output=True, text=True)
            if result.returncode == 0:
                info['cpu_model'] = result.stdout.strip()
        except:
            pass
            
        return info
    
    def _get_optimal_settings(self) -> Dict[str, Any]:
        """获取最优配置设置"""
        cpu_count = self.device_info['cpu_count']
        memory_gb = self.device_info['memory_total']
        
        # M2 Ultra 有20核CPU (16性能核 + 4效率核)
        # 76核GPU，192GB统一内存
        settings = {
            'n_jobs': min(cpu_count - 2, 16),  # 保留2核给系统，最多使用16个性能核
            'batch_size': self._calculate_optimal_batch_size(memory_gb),
            'num_workers': min(8, cpu_count // 2),  # 数据加载器工作进程
            'chunk_size': self._calculate_chunk_size(memory_gb),
            'use_mps': self.device_info['has_mps'],
            'memory_fraction': 0.8 if memory_gb >= 64 else 0.7,  # M2 Ultra通常有更多内存
        }
        
        return settings
    
    def _calculate_optimal_batch_size(self, memory_gb: float) -> int:
        """计算最优批次大小"""
        if memory_gb >= 128:  # M2 Ultra with 192GB
            return 2048
        elif memory_gb >= 64:   # M2 Ultra with 128GB
            return 1024
        elif memory_gb >= 32:   # M2 Pro/Max
            return 512
        else:
            return 256
    
    def _calculate_chunk_size(self, memory_gb: float) -> int:
        """计算数据处理块大小"""
        if memory_gb >= 128:
            return 100000
        elif memory_gb >= 64:
            return 50000
        else:
            return 25000
    
    def optimize_environment(self):
        """优化环境变量和设置"""
        logger.info("🚀 正在优化Apple M2 Ultra环境...")
        
        # 设置环境变量
        optimizations = {
            # NumPy优化 - 使用Apple的Accelerate框架
            'OPENBLAS_NUM_THREADS': str(self.optimization_settings['n_jobs']),
            'MKL_NUM_THREADS': str(self.optimization_settings['n_jobs']),
            'VECLIB_MAXIMUM_THREADS': str(self.optimization_settings['n_jobs']),
            
            # PyTorch优化
            'OMP_NUM_THREADS': str(self.optimization_settings['n_jobs']),
            'PYTORCH_ENABLE_MPS_FALLBACK': '1' if self.optimization_settings['use_mps'] else '0',
            
            # XGBoost优化
            'OMP_THREAD_LIMIT': str(self.optimization_settings['n_jobs']),
            
            # 内存优化
            'PYTHONHASHSEED': '0',  # 确保可重现性
            'MALLOC_ARENA_MAX': '2',  # 减少内存碎片
        }
        
        for key, value in optimizations.items():
            os.environ[key] = value
            logger.info(f"  设置 {key}={value}")
        
        # 设置多进程启动方法（macOS推荐）
        if hasattr(mp, 'set_start_method'):
            try:
                mp.set_start_method('spawn', force=True)
            except RuntimeError:
                pass  # 已经设置过
        
        logger.info("✅ 环境优化完成")
    
    def get_pytorch_device(self) -> torch.device:
        """获取最优PyTorch设备"""
        if self.optimization_settings['use_mps'] and torch.backends.mps.is_available():
            logger.info("🔥 使用Metal Performance Shaders (MPS)")
            return torch.device('mps')
        else:
            logger.info("💻 使用CPU (Apple Silicon优化)")
            return torch.device('cpu')
    
    def optimize_sklearn_params(self, estimator_params: Dict) -> Dict:
        """优化scikit-learn参数"""
        optimized = estimator_params.copy()
        optimized['n_jobs'] = self.optimization_settings['n_jobs']
        
        # 针对大内存的特殊优化
        if self.device_info['memory_total'] >= 64:
            if 'max_iter' in optimized:
                optimized['max_iter'] *= 2  # 可以运行更多迭代
            if 'n_estimators' in optimized:
                optimized['n_estimators'] = min(optimized.get('n_estimators', 100) * 2, 500)
        
        return optimized
    
    def optimize_pandas_settings(self):
        """优化Pandas设置"""
        import pandas as pd
        
        # 使用更多内存进行计算
        pd.set_option('compute.use_bottleneck', True)
        pd.set_option('compute.use_numexpr', True)
        
        # 对于大数据集，使用更大的块大小
        if self.device_info['memory_total'] >= 64:
            pd.set_option('mode.chained_assignment', None)  # 减少警告开销
            
        logger.info("✅ Pandas优化设置完成")
    
    def get_optimal_training_params(self) -> Dict[str, Any]:
        """获取最优训练参数"""
        return {
            'batch_size': self.optimization_settings['batch_size'],
            'num_workers': self.optimization_settings['num_workers'],
            'n_jobs': self.optimization_settings['n_jobs'],
            'device': self.get_pytorch_device(),
            'pin_memory': True,  # 利用统一内存架构
            'chunk_size': self.optimization_settings['chunk_size'],
            'memory_fraction': self.optimization_settings['memory_fraction']
        }
    
    def print_optimization_summary(self):
        """打印优化总结"""
        logger.info("\n" + "="*60)
        logger.info("🍎 Apple M2 Ultra 优化总结")
        logger.info("="*60)
        
        # 硬件信息
        logger.info("📱 硬件信息:")
        logger.info(f"  平台: {self.device_info['platform']}")
        logger.info(f"  处理器: {self.device_info.get('cpu_model', '未检测到')}")
        logger.info(f"  CPU核心: {self.device_info['cpu_count']} ({self.device_info['cpu_count_physical']} 物理)")
        logger.info(f"  内存: {self.device_info['memory_total']:.1f} GB")
        logger.info(f"  Apple Silicon: {'✅' if self.device_info['is_apple_silicon'] else '❌'}")
        logger.info(f"  MPS支持: {'✅' if self.device_info['has_mps'] else '❌'}")
        
        # 优化设置
        logger.info("\n⚙️ 优化设置:")
        logger.info(f"  并行任务数: {self.optimization_settings['n_jobs']}")
        logger.info(f"  批次大小: {self.optimization_settings['batch_size']}")
        logger.info(f"  数据加载器: {self.optimization_settings['num_workers']} 进程")
        logger.info(f"  数据块大小: {self.optimization_settings['chunk_size']:,}")
        logger.info(f"  内存使用率: {self.optimization_settings['memory_fraction']:.1%}")
        logger.info(f"  PyTorch设备: {self.get_pytorch_device()}")
        
        # 性能建议
        logger.info("\n💡 性能建议:")
        if self.device_info['memory_total'] >= 128:
            logger.info("  🚀 您的M2 Ultra配置可以处理大型数据集")
        if self.device_info['has_mps']:
            logger.info("  🔥 建议使用PyTorch的MPS加速")
        if self.device_info['cpu_count'] >= 16:
            logger.info("  ⚡ 可以使用高并行度训练")
            
        logger.info("="*60)

def setup_m2_ultra_optimization():
    """设置M2 Ultra优化（全局函数）"""
    optimizer = M2UltraOptimizer()
    optimizer.optimize_environment()
    optimizer.optimize_pandas_settings()
    optimizer.print_optimization_summary()
    
    return optimizer

# 自动优化装饰器
def m2_ultra_optimized(func):
    """M2 Ultra优化装饰器"""
    def wrapper(*args, **kwargs):
        optimizer = M2UltraOptimizer()
        optimizer.optimize_environment()
        
        # 注入优化参数
        if 'optimization_params' not in kwargs:
            kwargs['optimization_params'] = optimizer.get_optimal_training_params()
            
        return func(*args, **kwargs)
    
    return wrapper

# 检查是否在Apple Silicon上运行
def is_apple_silicon() -> bool:
    """检查是否在Apple Silicon上运行"""
    return platform.processor() == 'arm' or 'Apple' in platform.platform()

def get_recommended_settings() -> Dict[str, Any]:
    """获取推荐的M2 Ultra设置"""
    if not is_apple_silicon():
        logger.warning("⚠️ 当前不在Apple Silicon平台上运行")
        return {}
        
    optimizer = M2UltraOptimizer()
    return optimizer.get_optimal_training_params()

if __name__ == "__main__":
    # 运行硬件检测和优化建议
    optimizer = setup_m2_ultra_optimization()