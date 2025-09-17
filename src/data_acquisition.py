#!/usr/bin/env python3
"""
数据获取模块 - 从Kaggle下载健康相关数据集
"""

import os
import sys
import kaggle
import zipfile
from pathlib import Path
import pandas as pd
from typing import List, Dict, Optional
import logging
import requests
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class KaggleDataDownloader:
    """Kaggle数据集下载器"""
    
    def __init__(self, data_dir: str = "./data"):
        """
        初始化数据下载器
        
        Args:
            data_dir: 数据存储目录
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # 配置代理以利用Outline VPN加速
        self._setup_proxy_config()
        
        # 验证Kaggle API配置
        self._verify_kaggle_setup()
        
        # 健康数据集配置
        self.health_datasets = {
            "human_vital_signs": {
                "name": "nasirayub2/human-vital-sign-dataset",
                "description": "基础体征数据（心率、血压、血氧、体温）"
            },
            "health_metrics": {
                "name": "kukuroo3/health-metrics-dataset",
                "description": "综合健康指标数据集"
            },
            "wellness_dataset": {
                "name": "fatmamtalaat/wellness-dataset",
                "description": "健康状态分类数据"
            },
            "cvd_vital_signs": {
                "name": "johnsmith88/cvd-vital-signs",
                "description": "心血管疾病体征数据"
            },
            "wearable_health": {
                "name": "prashant111/wearable-sports-health-monitoring",
                "description": "可穿戴设备运动健康数据"
            },
            "fitlife_tracking": {
                "name": "nitishabharathi/fitlife-health-fitness-tracking",
                "description": "健身追踪数据集"
            }
        }
    
    def _setup_proxy_config(self):
        """配置代理以加速下载"""
        # 检测系统代理设置
        proxy_config = {}
        
        # 检查环境变量中的代理设置
        http_proxy = os.environ.get('http_proxy') or os.environ.get('HTTP_PROXY')
        https_proxy = os.environ.get('https_proxy') or os.environ.get('HTTPS_PROXY')
        
        if http_proxy:
            proxy_config['http'] = http_proxy
        if https_proxy:
            proxy_config['https'] = https_proxy
            
        # 如果没有环境变量，尝试检测常见的代理端口
        if not proxy_config:
            # 检测可能的Outline代理端口 (通常是系统代理)
            import socket
            common_proxy_ports = [1080, 1087, 8080, 8888, 7890, 10809]
            
            for port in common_proxy_ports:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(1)
                result = sock.connect_ex(('127.0.0.1', port))
                sock.close()
                
                if result == 0:  # 端口开放
                    logger.info(f"🚀 检测到本地代理端口: {port}")
                    # 对于SOCKS代理，我们需要特殊处理
                    if port == 1080:  # 常见SOCKS端口
                        os.environ['ALL_PROXY'] = f'socks5://127.0.0.1:{port}'
                    else:
                        proxy_config['http'] = f'http://127.0.0.1:{port}'
                        proxy_config['https'] = f'http://127.0.0.1:{port}'
                    break
        
        # 配置kaggle客户端代理
        if proxy_config or os.environ.get('ALL_PROXY'):
            logger.info("⚡ 代理配置已启用，将加速数据下载")
            # kaggle库会自动使用环境变量中的代理设置
            if proxy_config:
                os.environ.update({
                    'http_proxy': proxy_config.get('http', ''),
                    'https_proxy': proxy_config.get('https', '')
                })
        else:
            logger.info("📡 使用直接网络连接下载")
    
    def _verify_kaggle_setup(self) -> bool:
        """验证Kaggle API配置"""
        try:
            # 检查kaggle.json文件
            kaggle_config_path = Path.home() / ".kaggle" / "kaggle.json"
            if not kaggle_config_path.exists():
                logger.error("Kaggle API配置文件不存在，请先配置kaggle.json")
                logger.info("配置步骤：")
                logger.info("1. 在Kaggle网站生成API Token")
                logger.info("2. 下载kaggle.json文件到 ~/.kaggle/")
                logger.info("3. 设置权限: chmod 600 ~/.kaggle/kaggle.json")
                return False
            
            # 测试API连接
            kaggle.api.authenticate()
            logger.info("✅ Kaggle API配置验证成功")
            return True
            
        except Exception as e:
            logger.error(f"❌ Kaggle API配置验证失败: {e}")
            return False
    
    def download_dataset(self, dataset_name: str, extract: bool = True) -> bool:
        """
        下载指定的Kaggle数据集
        
        Args:
            dataset_name: 数据集名称（格式：username/dataset-name）
            extract: 是否自动解压
            
        Returns:
            下载是否成功
        """
        try:
            logger.info(f"📥 开始下载数据集: {dataset_name}")
            
            # 创建数据集特定目录
            dataset_dir = self.data_dir / dataset_name.split('/')[-1]
            dataset_dir.mkdir(exist_ok=True)
            
            # 下载数据集
            kaggle.api.dataset_download_files(
                dataset_name,
                path=dataset_dir,
                unzip=extract
            )
            
            logger.info(f"✅ {dataset_name} 下载完成")
            
            # 列出下载的文件
            files = list(dataset_dir.glob("*"))
            logger.info(f"📁 下载文件: {[f.name for f in files]}")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ {dataset_name} 下载失败: {e}")
            return False
    
    def download_health_datasets(self, datasets: Optional[List[str]] = None, 
                                max_workers: int = 3) -> Dict[str, bool]:
        """
        批量下载健康数据集（支持并发下载以加速）
        
        Args:
            datasets: 要下载的数据集列表，None表示下载所有
            max_workers: 最大并发下载数，建议2-3个以避免API限制
            
        Returns:
            下载结果字典
        """
        if datasets is None:
            datasets = list(self.health_datasets.keys())
        
        # 过滤出有效的数据集
        valid_datasets = []
        for dataset_key in datasets:
            if dataset_key in self.health_datasets:
                valid_datasets.append(dataset_key)
            else:
                logger.warning(f"⚠️ 未知数据集: {dataset_key}")
        
        if not valid_datasets:
            logger.error("❌ 没有有效的数据集可下载")
            return {}
            
        results = {}
        
        logger.info(f"🚀 开始并发下载 {len(valid_datasets)} 个健康数据集 (最大{max_workers}个并发)")
        logger.info("⚡ 使用Outline VPN加速网络连接...")
        
        def download_single_dataset(dataset_key: str) -> tuple:
            """下载单个数据集的包装函数"""
            try:
                dataset_info = self.health_datasets[dataset_key]
                dataset_name = dataset_info["name"]
                description = dataset_info["description"]
                
                logger.info(f"📋 开始下载: {description}")
                start_time = time.time()
                
                success = self.download_dataset(dataset_name)
                
                end_time = time.time()
                duration = end_time - start_time
                
                if success:
                    logger.info(f"✅ 完成下载: {description} (耗时: {duration:.1f}秒)")
                else:
                    logger.error(f"❌ 下载失败: {description}")
                    
                return dataset_key, success
                
            except Exception as e:
                logger.error(f"❌ 下载异常 {dataset_key}: {e}")
                return dataset_key, False
        
        # 使用线程池并发下载
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有下载任务
            future_to_dataset = {
                executor.submit(download_single_dataset, dataset_key): dataset_key 
                for dataset_key in valid_datasets
            }
            
            # 收集结果
            for future in as_completed(future_to_dataset):
                dataset_key, success = future.result()
                results[dataset_key] = success
        
        # 下载结果统计
        success_count = sum(results.values())
        total_count = len(results)
        
        logger.info(f"\n📊 下载完成统计:")
        logger.info(f"✅ 成功: {success_count}/{total_count}")
        logger.info(f"❌ 失败: {total_count - success_count}/{total_count}")
        
        if success_count > 0:
            logger.info(f"🎉 成功下载 {success_count} 个数据集到 {self.data_dir}")
        
        return results
    
    def list_available_datasets(self) -> None:
        """列出所有可用的健康数据集"""
        logger.info("📋 可用的健康数据集:")
        for key, info in self.health_datasets.items():
            logger.info(f"  {key}: {info['description']}")
            logger.info(f"    Kaggle: {info['name']}")
    
    def get_dataset_info(self, dataset_name: str) -> Optional[Dict]:
        """
        获取数据集详细信息
        
        Args:
            dataset_name: Kaggle数据集名称
            
        Returns:
            数据集信息字典
        """
        try:
            dataset_info = kaggle.api.dataset_view(dataset_name)
            return {
                'title': dataset_info.title,
                'size': dataset_info.totalBytes,
                'files': len(dataset_info.files),
                'description': dataset_info.description,
                'url': dataset_info.url
            }
        except Exception as e:
            logger.error(f"无法获取数据集 {dataset_name} 的信息: {e}")
            return None
    
    def validate_downloaded_data(self) -> Dict[str, Dict]:
        """
        验证已下载的数据集
        
        Returns:
            验证结果字典
        """
        validation_results = {}
        
        logger.info("🔍 开始验证已下载的数据集...")
        
        for subdir in self.data_dir.iterdir():
            if subdir.is_dir():
                dataset_name = subdir.name
                csv_files = list(subdir.glob("*.csv"))
                
                validation_info = {
                    'path': str(subdir),
                    'csv_files': len(csv_files),
                    'file_names': [f.name for f in csv_files],
                    'total_size': sum(f.stat().st_size for f in csv_files),
                    'status': 'valid' if csv_files else 'no_csv_files'
                }
                
                # 尝试读取CSV文件验证格式
                if csv_files:
                    try:
                        sample_df = pd.read_csv(csv_files[0], nrows=5)
                        validation_info.update({
                            'sample_columns': list(sample_df.columns),
                            'sample_rows': len(sample_df),
                            'readable': True
                        })
                    except Exception as e:
                        validation_info.update({
                            'error': str(e),
                            'readable': False,
                            'status': 'corrupted'
                        })
                
                validation_results[dataset_name] = validation_info
        
        # 打印验证结果
        for dataset, info in validation_results.items():
            status_emoji = "✅" if info['status'] == 'valid' else "❌"
            logger.info(f"{status_emoji} {dataset}: {info['csv_files']} CSV files, {info['total_size']//1024//1024}MB")
            if info.get('sample_columns'):
                logger.info(f"   列: {info['sample_columns'][:5]}...")
        
        return validation_results

# 命令行接口
def main():
    """主函数 - 命令行接口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Kaggle健康数据集下载工具")
    parser.add_argument("--data-dir", default="./data", help="数据存储目录")
    parser.add_argument("--datasets", nargs="+", help="指定要下载的数据集")
    parser.add_argument("--list", action="store_true", help="列出所有可用数据集")
    parser.add_argument("--validate", action="store_true", help="验证已下载的数据集")
    
    args = parser.parse_args()
    
    downloader = KaggleDataDownloader(args.data_dir)
    
    if args.list:
        downloader.list_available_datasets()
    elif args.validate:
        downloader.validate_downloaded_data()
    else:
        results = downloader.download_health_datasets(args.datasets)
        
        # 下载完成后自动验证
        if any(results.values()):
            logger.info("\n🔍 自动验证下载的数据...")
            downloader.validate_downloaded_data()

if __name__ == "__main__":
    main()