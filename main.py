#!/usr/bin/env python3
"""
健康助手模型训练主执行脚本
完整的端到端训练流程：数据获取 → 预处理 → 特征工程 → 模型训练 → 评估 → 部署
"""

import os
import sys
import argparse
import logging
from pathlib import Path
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')

# 添加src目录到路径
sys.path.append(str(Path(__file__).parent / "src"))

# 导入自定义模块
try:
    from data_acquisition import KaggleDataDownloader
    from data_preprocessing import HealthDataPreprocessor, process_multiple_datasets
    from feature_engineering import MedicalFeatureEngineer, engineer_health_features
    from model_training import HealthModelTrainer, train_health_models
    from model_evaluation import ModelEvaluator, evaluate_health_models
    # M2 Ultra优化支持
    from m2_ultra_optimizer import setup_m2_ultra_optimization, is_apple_silicon
except ImportError as e:
    print(f"❌ 导入模块失败: {e}")
    print("请确保在项目根目录下运行此脚本")
    sys.exit(1)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class HealthAssistantTrainer:
    """健康助手完整训练流水线"""
    
    def __init__(self, config: Dict):
        """
        初始化训练器
        
        Args:
            config: 训练配置字典
        """
        self.config = config
        self.data_dir = Path(config.get('data_dir', './data'))
        self.models_dir = Path(config.get('models_dir', './models'))
        self.processed_data_dir = Path(config.get('processed_data_dir', './data/processed'))
        
        # M2 Ultra优化初始化
        self.m2_optimizer = None
        if config.get('enable_m2_optimization', is_apple_silicon()):
            logger.info("🍎 检测到Apple Silicon，启用M2 Ultra优化...")
            self.m2_optimizer = setup_m2_ultra_optimization()
        
        # 创建必要目录
        self.data_dir.mkdir(exist_ok=True)
        self.models_dir.mkdir(exist_ok=True)
        self.processed_data_dir.mkdir(exist_ok=True)
        
        # 训练状态
        self.training_history = {}
        self.final_results = {}
        
        logger.info("🚀 健康助手训练器初始化完成")
        logger.info(f"📁 数据目录: {self.data_dir}")
        logger.info(f"🤖 模型目录: {self.models_dir}")
        if self.m2_optimizer:
            logger.info("⚡ M2 Ultra优化已启用")
    
    def step1_data_acquisition(self) -> bool:
        """步骤1: 数据获取"""
        logger.info("\n" + "="*60)
        logger.info("📥 步骤1: 数据获取")
        logger.info("="*60)
        
        try:
            # 初始化下载器
            downloader = KaggleDataDownloader(str(self.data_dir))
            
            # 获取配置中的数据集列表
            datasets = self.config.get('datasets', None)
            
            # 下载数据集
            if self.config.get('download_data', True):
                logger.info("🔽 开始下载Kaggle数据集...")
                results = downloader.download_health_datasets(datasets)
                
                # 检查下载结果
                success_count = sum(results.values())
                total_count = len(results)
                
                if success_count == 0:
                    logger.error("❌ 所有数据集下载失败")
                    return False
                
                logger.info(f"✅ 数据下载完成: {success_count}/{total_count} 成功")
            else:
                logger.info("⏭️ 跳过数据下载（使用现有数据）")
            
            # 验证下载的数据
            validation_results = downloader.validate_downloaded_data()
            valid_datasets = [name for name, info in validation_results.items() 
                            if info.get('status') == 'valid']
            
            if not valid_datasets:
                logger.error("❌ 没有找到有效的数据集")
                return False
            
            logger.info(f"✅ 找到 {len(valid_datasets)} 个有效数据集: {valid_datasets}")
            self.training_history['valid_datasets'] = valid_datasets
            
            return True
            
        except Exception as e:
            logger.error(f"❌ 数据获取失败: {e}")
            return False
    
    def step2_data_preprocessing(self) -> bool:
        """步骤2: 数据预处理"""
        logger.info("\n" + "="*60)
        logger.info("🧹 步骤2: 数据预处理")
        logger.info("="*60)
        
        try:
            # 批量处理数据集
            logger.info("🔄 开始批量数据预处理...")
            
            results = process_multiple_datasets(
                str(self.data_dir),
                str(self.processed_data_dir)
            )
            
            # 检查处理结果
            successful_datasets = {name: (df, report) for name, (df, report) in results.items() 
                                 if df is not None}
            
            if not successful_datasets:
                logger.error("❌ 所有数据集预处理失败")
                return False
            
            logger.info(f"✅ 数据预处理完成: {len(successful_datasets)} 个数据集")
            
            # 合并所有处理过的数据集
            logger.info("🔗 开始合并数据集...")
            all_dataframes = []
            total_rows = 0
            
            for name, (df, report) in successful_datasets.items():
                logger.info(f"  合并 {name}: {df.shape[0]} 行, {df.shape[1]} 列")
                all_dataframes.append(df)
                total_rows += df.shape[0]
            
            # 合并数据
            if all_dataframes:
                combined_df = pd.concat(all_dataframes, ignore_index=True, sort=False)
                
                # 最终清理
                preprocessor = HealthDataPreprocessor()
                final_df, final_report = preprocessor.process_dataset(combined_df, "combined")
                
                # 保存合并后的数据
                output_file = self.processed_data_dir / "combined_health_data.csv"
                final_df.to_csv(output_file, index=False)
                
                logger.info(f"✅ 数据合并完成: {final_df.shape[0]} 行, {final_df.shape[1]} 列")
                logger.info(f"💾 合并数据已保存: {output_file}")
                
                self.training_history['combined_data_shape'] = final_df.shape
                self.training_history['preprocessing_report'] = final_report
                
                return True
            else:
                logger.error("❌ 没有可合并的数据")
                return False
                
        except Exception as e:
            logger.error(f"❌ 数据预处理失败: {e}")
            return False
    
    def step3_feature_engineering(self) -> bool:
        """步骤3: 特征工程"""
        logger.info("\n" + "="*60)
        logger.info("⚙️ 步骤3: 特征工程")
        logger.info("="*60)
        
        try:
            # 读取合并后的数据
            data_file = self.processed_data_dir / "combined_health_data.csv"
            if not data_file.exists():
                logger.error(f"❌ 找不到合并数据文件: {data_file}")
                return False
            
            logger.info(f"📖 加载数据: {data_file}")
            df = pd.read_csv(data_file)
            logger.info(f"📊 数据规模: {df.shape}")
            
            # 执行特征工程
            logger.info("🔧 开始特征工程...")
            target_col = self.config.get('target_column')
            
            if target_col and target_col in df.columns:
                logger.info(f"🎯 目标列: {target_col}")
            else:
                # 创建目标变量（基于健康风险评分）
                logger.info("🎯 创建目标变量...")
                engineer = MedicalFeatureEngineer()
                df_temp = engineer.create_derived_features(df)
                
                if 'cardiovascular_risk_score' in df_temp.columns:
                    # 基于心血管风险评分创建分类目标
                    df_temp['health_level'] = pd.cut(
                        df_temp['cardiovascular_risk_score'],
                        bins=[-float('inf'), 2, 5, float('inf')],
                        labels=[0, 1, 2]  # 0: 低风险, 1: 中风险, 2: 高风险
                    )
                    target_col = 'health_level'
                    df = df_temp
                    logger.info(f"✅ 创建目标变量: {target_col}")
                else:
                    logger.error("❌ 无法创建目标变量")
                    return False
            
            # 完整特征工程
            df_engineered, feature_report = engineer_health_features(df, target_col)
            
            # 移除包含NaN的目标变量行
            if target_col in df_engineered.columns:
                before_count = len(df_engineered)
                df_engineered = df_engineered.dropna(subset=[target_col])
                after_count = len(df_engineered)
                
                if after_count < before_count:
                    logger.info(f"🧹 移除 {before_count - after_count} 行缺失目标值的数据")
            
            # 检查最终数据质量
            if len(df_engineered) < 100:
                logger.error(f"❌ 数据量不足，仅有 {len(df_engineered)} 行")
                return False
            
            # 检查目标变量分布
            if target_col in df_engineered.columns:
                target_dist = df_engineered[target_col].value_counts().sort_index()
                logger.info(f"📊 目标变量分布:\n{target_dist}")
                
                # 确保每个类别至少有足够的样本
                min_samples_per_class = 10
                if target_dist.min() < min_samples_per_class:
                    logger.warning(f"⚠️ 某些类别样本数量不足（< {min_samples_per_class}）")
            
            # 保存特征工程后的数据
            output_file = self.processed_data_dir / "engineered_health_data.csv"
            df_engineered.to_csv(output_file, index=False)
            
            logger.info(f"✅ 特征工程完成: {df_engineered.shape}")
            logger.info(f"💾 数据已保存: {output_file}")
            
            self.training_history['engineered_data_shape'] = df_engineered.shape
            self.training_history['feature_report'] = feature_report
            self.training_history['target_column'] = target_col
            
            return True
            
        except Exception as e:
            logger.error(f"❌ 特征工程失败: {e}")
            return False
    
    def step4_model_training(self) -> bool:
        """步骤4: 模型训练"""
        logger.info("\n" + "="*60)
        logger.info("🤖 步骤4: 模型训练")
        logger.info("="*60)
        
        try:
            # 读取特征工程后的数据
            data_file = self.processed_data_dir / "engineered_health_data.csv"
            if not data_file.exists():
                logger.error(f"❌ 找不到特征工程数据文件: {data_file}")
                return False
            
            logger.info(f"📖 加载特征工程数据: {data_file}")
            df = pd.read_csv(data_file)
            
            target_col = self.training_history.get('target_column')
            if not target_col or target_col not in df.columns:
                logger.error("❌ 目标列未找到")
                return False
            
            logger.info(f"🎯 目标列: {target_col}")
            logger.info(f"📊 训练数据规模: {df.shape}")
            
            # 确定任务类型
            unique_targets = df[target_col].nunique()
            if unique_targets <= 10:  # 分类任务
                task_type = 'classification'
                logger.info(f"📋 任务类型: 分类 ({unique_targets} 类)")
            else:  # 回归任务
                task_type = 'regression'
                logger.info(f"📈 任务类型: 回归")
            
            # 开始训练 (使用M2优化)
            logger.info("🚀 开始模型训练...")
            if self.m2_optimizer:
                logger.info("⚡ 使用M2 Ultra优化进行训练")
                # 获取M2优化参数
                optimization_params = self.m2_optimizer.get_optimal_training_params()
                trainer = train_health_models(df, target_col, task_type, optimization_params=optimization_params)
            else:
                trainer = train_health_models(df, target_col, task_type)
            
            # 获取训练结果
            training_report = trainer.generate_training_report()
            final_evaluation = trainer.evaluate_final_model()
            
            # 保存训练器（包含所有模型）
            import joblib
            trainer_file = self.models_dir / "trainer.pkl"
            joblib.dump(trainer, trainer_file)
            logger.info(f"💾 训练器已保存: {trainer_file}")
            
            self.training_history['training_report'] = training_report
            self.training_history['final_evaluation'] = final_evaluation
            self.training_history['task_type'] = task_type
            
            logger.info("✅ 模型训练完成")
            return True
            
        except Exception as e:
            logger.error(f"❌ 模型训练失败: {e}")
            return False
    
    def step5_model_evaluation(self) -> bool:
        """步骤5: 模型评估"""
        logger.info("\n" + "="*60)
        logger.info("📈 步骤5: 模型评估")
        logger.info("="*60)
        
        try:
            # 加载训练器
            import joblib
            trainer_file = self.models_dir / "trainer.pkl"
            
            if not trainer_file.exists():
                logger.error(f"❌ 找不到训练器文件: {trainer_file}")
                return False
            
            logger.info(f"📖 加载训练器: {trainer_file}")
            trainer = joblib.load(trainer_file)
            
            # 创建评估器
            task_type = self.training_history.get('task_type', 'classification')
            evaluator = ModelEvaluator(task_type=task_type)
            
            # 评估所有模型
            logger.info("📊 开始全面模型评估...")
            
            valid_models = {name: info['model'] for name, info in trainer.models.items() 
                          if 'model' in info and 'error' not in info}
            
            if not valid_models:
                logger.error("❌ 没有可评估的模型")
                return False
            
            logger.info(f"🔍 评估 {len(valid_models)} 个模型: {list(valid_models.keys())}")
            
            # 逐个评估模型
            for model_name, model in valid_models.items():
                logger.info(f"  评估模型: {model_name}")
                evaluator.evaluate_model(
                    model, trainer.X_test_scaled, trainer.y_test, model_name
                )
            
            # 模型比较
            logger.info("📊 生成模型比较报告...")
            comparison_df = evaluator.compare_models()
            
            # 创建评估图表
            logger.info("📈 生成评估图表...")
            evaluator.create_comprehensive_plots(
                feature_names=trainer.feature_names,
                class_names=None
            )
            
            # 生成详细评估报告
            evaluation_report = evaluator.generate_evaluation_report(
                str(self.models_dir / "evaluation_report.json")
            )
            
            self.training_history['evaluation_report'] = evaluation_report
            self.final_results = evaluation_report
            
            logger.info("✅ 模型评估完成")
            return True
            
        except Exception as e:
            logger.error(f"❌ 模型评估失败: {e}")
            return False
    
    def step6_create_summary(self) -> bool:
        """步骤6: 创建训练总结"""
        logger.info("\n" + "="*60)
        logger.info("📋 步骤6: 创建训练总结")
        logger.info("="*60)
        
        try:
            # 创建总结报告
            summary = {
                "project_name": "健康助手AI模型训练",
                "training_date": pd.Timestamp.now().isoformat(),
                "config": self.config,
                "training_history": self.training_history,
                "final_results": self.final_results,
                "files_generated": {
                    "models_dir": str(self.models_dir),
                    "data_dir": str(self.data_dir),
                    "processed_data_dir": str(self.processed_data_dir)
                }
            }
            
            # 保存总结报告
            import json
            summary_file = Path("training_summary.json")
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
            
            logger.info(f"💾 训练总结已保存: {summary_file}")
            
            # 打印关键结果
            logger.info("\n🎉 训练流程完成总结:")
            logger.info("="*50)
            
            if 'combined_data_shape' in self.training_history:
                shape = self.training_history['combined_data_shape']
                logger.info(f"📊 最终数据规模: {shape[0]} 行 × {shape[1]} 列")
            
            if 'training_report' in self.training_history:
                report = self.training_history['training_report']
                logger.info(f"🤖 训练模型数量: {len(report.get('models_trained', []))}")
                
                best_model = report.get('best_model', {})
                if best_model.get('name'):
                    logger.info(f"🏆 最佳模型: {best_model['name']}")
                    logger.info(f"📈 最佳分数: {best_model.get('score', 'N/A'):.4f}")
            
            if 'final_evaluation' in self.training_history:
                eval_results = self.training_history['final_evaluation']
                if 'metrics' in eval_results:
                    metrics = eval_results['metrics']
                    logger.info("📊 测试集性能:")
                    for metric, value in list(metrics.items())[:5]:  # 显示前5个指标
                        if isinstance(value, (int, float)):
                            logger.info(f"  {metric}: {value:.4f}")
            
            logger.info(f"📁 模型文件: {self.models_dir}")
            logger.info(f"📈 评估图表: ./plots/")
            logger.info("="*50)
            
            return True
            
        except Exception as e:
            logger.error(f"❌ 创建总结失败: {e}")
            return False
    
    def run_complete_pipeline(self) -> bool:
        """运行完整的训练流水线"""
        logger.info("🚀 开始健康助手AI完整训练流水线")
        logger.info(f"⏰ 开始时间: {pd.Timestamp.now()}")
        
        steps = [
            ("数据获取", self.step1_data_acquisition),
            ("数据预处理", self.step2_data_preprocessing),
            ("特征工程", self.step3_feature_engineering),
            ("模型训练", self.step4_model_training),
            ("模型评估", self.step5_model_evaluation),
            ("创建总结", self.step6_create_summary)
        ]
        
        start_time = pd.Timestamp.now()
        
        for step_name, step_func in steps:
            step_start = pd.Timestamp.now()
            logger.info(f"\n⏳ 开始执行: {step_name}")
            
            success = step_func()
            
            step_duration = pd.Timestamp.now() - step_start
            
            if success:
                logger.info(f"✅ {step_name} 完成 (耗时: {step_duration})")
            else:
                logger.error(f"❌ {step_name} 失败")
                logger.error("🛑 训练流水线中断")
                return False
        
        total_duration = pd.Timestamp.now() - start_time
        
        logger.info("\n" + "🎉" * 20)
        logger.info("🎉 健康助手AI训练流水线全部完成！")
        logger.info(f"⏰ 总耗时: {total_duration}")
        logger.info("🎉" * 20 + "\n")
        
        return True

def create_default_config() -> Dict:
    """创建默认配置"""
    return {
        'data_dir': './data',
        'models_dir': './models',
        'processed_data_dir': './data/processed',
        'download_data': True,
        'datasets': None,  # None表示下载所有默认数据集
        'target_column': None,  # None表示自动创建
        'task_type': 'auto',  # auto, classification, regression
        'random_state': 42,
        'test_size': 0.2,
        'validation_size': 0.1
    }

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="健康助手AI完整训练流水线")
    
    parser.add_argument("--config", help="配置文件路径（JSON格式）")
    parser.add_argument("--data-dir", default="./data", help="数据目录")
    parser.add_argument("--models-dir", default="./models", help="模型输出目录")
    parser.add_argument("--no-download", action="store_true", help="跳过数据下载")
    parser.add_argument("--target-col", help="目标列名")
    parser.add_argument("--task-type", choices=['auto', 'classification', 'regression'], 
                       default='auto', help="任务类型")
    parser.add_argument("--steps", nargs="+", choices=['1', '2', '3', '4', '5', '6'], 
                       help="只执行指定步骤（1:数据获取 2:预处理 3:特征工程 4:训练 5:评估 6:总结）")
    
    args = parser.parse_args()
    
    # 创建配置
    if args.config and Path(args.config).exists():
        import json
        with open(args.config, 'r', encoding='utf-8') as f:
            config = json.load(f)
        logger.info(f"📖 加载配置文件: {args.config}")
    else:
        config = create_default_config()
        logger.info("📋 使用默认配置")
    
    # 覆盖命令行参数
    if args.data_dir:
        config['data_dir'] = args.data_dir
    if args.models_dir:
        config['models_dir'] = args.models_dir
    if args.no_download:
        config['download_data'] = False
    if args.target_col:
        config['target_column'] = args.target_col
    if args.task_type:
        config['task_type'] = args.task_type
    
    # 初始化训练器
    trainer = HealthAssistantTrainer(config)
    
    # 执行指定步骤或完整流水线
    if args.steps:
        logger.info(f"🎯 执行指定步骤: {args.steps}")
        
        step_mapping = {
            '1': trainer.step1_data_acquisition,
            '2': trainer.step2_data_preprocessing,
            '3': trainer.step3_feature_engineering,
            '4': trainer.step4_model_training,
            '5': trainer.step5_model_evaluation,
            '6': trainer.step6_create_summary
        }
        
        for step_num in args.steps:
            if step_num in step_mapping:
                success = step_mapping[step_num]()
                if not success:
                    logger.error(f"❌ 步骤 {step_num} 执行失败")
                    sys.exit(1)
    else:
        # 执行完整流水线
        success = trainer.run_complete_pipeline()
        if not success:
            logger.error("❌ 训练流水线执行失败")
            sys.exit(1)
    
    logger.info("🎉 程序执行完成！")

if __name__ == "__main__":
    main()