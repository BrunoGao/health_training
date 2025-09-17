#!/usr/bin/env python3
"""
真实数据训练演示脚本 - 使用真实的健康数据集进行训练
"""

import sys
import logging
from pathlib import Path
import pandas as pd
import numpy as np

# 添加src目录到路径
sys.path.append(str(Path(__file__).parent / "src"))

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def check_kaggle_setup():
    """检查Kaggle API配置"""
    kaggle_config_path = Path.home() / ".kaggle" / "kaggle.json"
    
    if not kaggle_config_path.exists():
        logger.error("❌ Kaggle API配置文件不存在")
        logger.info("📋 配置步骤:")
        logger.info("1. 访问 https://www.kaggle.com/settings")
        logger.info("2. 点击 'Create New Token' 下载 kaggle.json")
        logger.info("3. 将文件放到 ~/.kaggle/kaggle.json")
        logger.info("4. 设置权限: chmod 600 ~/.kaggle/kaggle.json")
        return False
    
    try:
        import kaggle
        kaggle.api.authenticate()
        logger.info("✅ Kaggle API配置正确")
        return True
    except Exception as e:
        logger.error(f"❌ Kaggle API认证失败: {e}")
        return False

def demonstrate_real_vs_synthetic():
    """演示真实数据vs模拟数据的区别"""
    logger.info("🔍 演示真实数据 vs 模拟数据的区别")
    logger.info("="*60)
    
    # 检查Kaggle配置
    has_kaggle = check_kaggle_setup()
    
    if has_kaggle:
        logger.info("\n✅ 可以使用真实Kaggle数据集:")
        show_available_datasets()
        logger.info("\n🚀 要使用真实数据，运行:")
        logger.info("python3 main.py")
    else:
        logger.info("\n⚠️ 无Kaggle配置，只能使用模拟数据")
    
    logger.info("\n📊 当前demo.py使用的是**模拟数据**:")
    logger.info("  - generate_synthetic_health_data() 函数生成")
    logger.info("  - 1000条人工合成的健康数据")
    logger.info("  - 基于医学知识的统计分布")
    logger.info("  - 不需要网络连接或API配置")
    
    logger.info("\n🎯 真实数据训练的优势:")
    logger.info("  - 真实的患者数据模式")
    logger.info("  - 更大的数据量(通常10K-1M条记录)")
    logger.info("  - 真实的数据质量问题和挑战")
    logger.info("  - 更好的泛化性能")

def show_available_datasets():
    """显示可用的健康数据集"""
    datasets = {
        "nasirayub2/human-vital-sign-dataset": "基础体征数据（心率、血压、血氧、体温）",
        "kukuroo3/health-metrics-dataset": "综合健康指标数据集", 
        "fatmamtalaat/wellness-dataset": "健康状态分类数据",
        "johnsmith88/cvd-vital-signs": "心血管疾病体征数据",
        "prashant111/wearable-sports-health-monitoring": "可穿戴设备运动健康数据",
        "nitishabharathi/fitlife-health-fitness-tracking": "健身追踪数据集"
    }
    
    logger.info("📋 可用的真实健康数据集:")
    for i, (name, desc) in enumerate(datasets.items(), 1):
        logger.info(f"  {i}. {name}")
        logger.info(f"     {desc}")

def show_training_comparison():
    """显示不同训练方式的比较"""
    logger.info("\n📈 不同训练方式比较:")
    logger.info("-" * 60)
    
    comparison_table = """
| 方面           | demo.py (模拟数据)      | main.py (真实数据)        |
|---------------|----------------------|-------------------------|
| 数据来源       | 人工生成              | Kaggle真实数据集         |
| 数据量         | 1000条                | 10K-1M条                |
| 网络要求       | 无需网络              | 需要下载数据集           |
| API配置        | 不需要                | 需要Kaggle API Token    |
| 训练时间       | 快速(30秒)            | 较长(几分钟到几小时)      |
| 模型性能       | 100%(过拟合风险)       | 更真实的性能指标         |
| 数据质量       | 完美数据              | 真实的缺失值和噪声       |
| 学习价值       | 了解流程              | 真实项目经验            |
"""
    
    print(comparison_table)

def create_kaggle_config_template():
    """创建Kaggle配置模板"""
    template = {
        "username": "your_kaggle_username",
        "key": "your_api_key_here"
    }
    
    logger.info("\n📝 kaggle.json 配置文件模板:")
    import json
    print(json.dumps(template, indent=2))

def main():
    """主函数"""
    logger.info("🚀 真实数据训练演示指南")
    logger.info("="*60)
    
    demonstrate_real_vs_synthetic()
    show_training_comparison()
    create_kaggle_config_template()
    
    logger.info("\n🎯 总结:")
    logger.info("  demo.py     = 模拟数据演示 (快速测试)")
    logger.info("  main.py     = 真实数据训练 (生产级)")
    logger.info("  simple_api.py = API服务器")
    
    logger.info("\n🔧 推荐使用流程:")
    logger.info("  1. 先运行 demo.py 了解系统")
    logger.info("  2. 配置 Kaggle API")  
    logger.info("  3. 运行 main.py 进行真实训练")
    logger.info("  4. 启动 API 服务")

if __name__ == "__main__":
    main()