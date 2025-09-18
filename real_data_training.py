#!/usr/bin/env python3
"""
真实健康数据集训练脚本 - Apple M2 Ultra 优化版
使用解压的多个真实健康数据集进行训练
"""

import sys
import time
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import warnings
warnings.filterwarnings('ignore')

# 添加src目录到路径
sys.path.append(str(Path(__file__).parent / "src"))

# 导入M2优化模块
try:
    from m2_ultra_optimizer import setup_m2_ultra_optimization, m2_ultra_optimized
    from feature_engineering import MedicalFeatureEngineer
    from model_training import train_health_models
    from model_evaluation import ModelEvaluator
except ImportError as e:
    print(f"❌ 导入模块失败: {e}")
    sys.exit(1)

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 初始化M2 Ultra优化
optimizer = setup_m2_ultra_optimization()

def load_multiple_datasets():
    """加载多个真实健康数据集"""
    logger.info("🗂️ 加载多个真实健康数据集...")
    
    data_dir = Path("./data")
    datasets = {}
    
    # 1. Health Metrics Dataset (主要数据集)
    health_metrics_path = data_dir / "Health_Metrics_Dataset" / "healthcare_dataset.csv"
    if health_metrics_path.exists():
        logger.info(f"📊 加载健康指标数据集: {health_metrics_path}")
        df_health = pd.read_csv(health_metrics_path)
        logger.info(f"  数据量: {df_health.shape[0]:,} 条记录, {df_health.shape[1]} 个特征")
        datasets['health_metrics'] = df_health
    
    # 2. CVD Vital Signs
    cvd_path = data_dir / "CVD_Vital_Signs" / "heart.csv"
    if cvd_path.exists():
        logger.info(f"❤️ 加载心血管数据集: {cvd_path}")
        df_cvd = pd.read_csv(cvd_path)
        logger.info(f"  数据量: {df_cvd.shape[0]:,} 条记录, {df_cvd.shape[1]} 个特征")
        datasets['cvd_vital_signs'] = df_cvd
    
    # 3. Disease Symptoms Dataset
    disease_path = data_dir / "Disease_Symptoms_and_Patient_Profile" / "Disease_symptom_and_patient_profile_dataset.csv"
    if disease_path.exists():
        logger.info(f"🏥 加载疾病症状数据集: {disease_path}")
        df_disease = pd.read_csv(disease_path)
        logger.info(f"  数据量: {df_disease.shape[0]:,} 条记录, {df_disease.shape[1]} 个特征")
        datasets['disease_symptoms'] = df_disease
    
    # 4. Stroke Prediction Dataset
    stroke_path = data_dir / "Stroke_Prediction_Dataset" / "healthcare-dataset-stroke-data.csv"
    if stroke_path.exists():
        logger.info(f"🧠 加载中风预测数据集: {stroke_path}")
        df_stroke = pd.read_csv(stroke_path)
        logger.info(f"  数据量: {df_stroke.shape[0]:,} 条记录, {df_stroke.shape[1]} 个特征")
        datasets['stroke_prediction'] = df_stroke
    
    # 5. Heart Failure Dataset
    heart_failure_path = data_dir / "Heart_Failure_Prediction_Dataset" / "heart.csv"
    if heart_failure_path.exists():
        logger.info(f"💓 加载心力衰竭数据集: {heart_failure_path}")
        df_heart = pd.read_csv(heart_failure_path)
        logger.info(f"  数据量: {df_heart.shape[0]:,} 条记录, {df_heart.shape[1]} 个特征")
        datasets['heart_failure'] = df_heart
    
    logger.info(f"✅ 成功加载 {len(datasets)} 个数据集")
    return datasets

@m2_ultra_optimized
def preprocess_health_metrics_dataset(df, optimization_params=None):
    """预处理健康指标数据集"""
    logger.info("🔧 预处理健康指标数据集...")
    
    df_processed = df.copy()
    
    # 数据清理
    logger.info("  清理缺失值和异常值...")
    df_processed = df_processed.dropna()
    
    # 特征工程
    logger.info("  创建数值特征...")
    
    # 年龄特征
    if 'Age' in df_processed.columns:
        df_processed['Age'] = pd.to_numeric(df_processed['Age'], errors='coerce')
        df_processed['age_group'] = pd.cut(df_processed['Age'], 
                                         bins=[0, 18, 30, 50, 65, 100],
                                         labels=['child', 'young', 'adult', 'senior', 'elderly'])
    
    # 账单金额特征 (如果存在)
    if 'Billing Amount' in df_processed.columns:
        df_processed['Billing Amount'] = pd.to_numeric(df_processed['Billing Amount'], errors='coerce')
        df_processed['high_cost'] = (df_processed['Billing Amount'] > df_processed['Billing Amount'].median()).astype(int)
    
    # 医疗条件风险分级
    if 'Medical Condition' in df_processed.columns:
        high_risk_conditions = ['Cancer', 'Diabetes', 'Hypertension', 'Asthma', 'Obesity']
        df_processed['high_risk_condition'] = df_processed['Medical Condition'].isin(high_risk_conditions).astype(int)
        
        # 创建目标变量
        df_processed['health_risk_level'] = df_processed['high_risk_condition']
    
    # 编码分类变量
    logger.info("  编码分类变量...")
    categorical_columns = ['Gender', 'Blood Type', 'Medical Condition', 'Insurance Provider', 'Admission Type']
    
    for col in categorical_columns:
        if col in df_processed.columns:
            # 使用get_dummies进行one-hot编码
            dummies = pd.get_dummies(df_processed[col], prefix=col.lower().replace(' ', '_'), drop_first=True)
            df_processed = pd.concat([df_processed, dummies], axis=1)
    
    logger.info(f"  ✅ 预处理完成，最终形状: {df_processed.shape}")
    return df_processed

@m2_ultra_optimized
def train_on_health_metrics(df_processed, optimization_params=None):
    """在健康指标数据集上训练模型"""
    logger.info("🤖 开始M2 Ultra优化的健康指标模型训练...")
    
    # 选择特征和目标
    # 数值特征
    numeric_features = ['Age']
    if 'Billing Amount' in df_processed.columns:
        numeric_features.append('Billing Amount')
    
    # 分类特征 (已编码)
    categorical_features = [col for col in df_processed.columns 
                          if any(prefix in col for prefix in ['gender_', 'blood_type_', 'medical_condition_', 
                                                             'insurance_provider_', 'admission_type_'])]
    
    # 工程特征
    engineered_features = ['high_cost', 'high_risk_condition']
    engineered_features = [f for f in engineered_features if f in df_processed.columns]
    
    # 组合所有特征
    all_features = numeric_features + categorical_features + engineered_features
    all_features = [f for f in all_features if f in df_processed.columns]
    
    # 目标变量
    target_col = 'health_risk_level'
    
    logger.info(f"📊 特征数量: {len(all_features)}")
    logger.info(f"🎯 目标变量: {target_col}")
    
    # 准备训练数据
    X = df_processed[all_features].fillna(0)
    y = df_processed[target_col]
    
    # 移除缺失值
    mask = ~(X.isnull().any(axis=1) | y.isnull())
    X = X[mask]
    y = y[mask]
    
    logger.info(f"🚀 最终训练数据: {X.shape[0]:,} 样本, {X.shape[1]} 特征")
    logger.info(f"📈 目标分布: {y.value_counts().to_dict()}")
    
    # 使用M2优化训练模型
    if optimization_params:
        logger.info("⚡ 使用M2 Ultra优化参数训练")
        trainer = train_health_models(
            pd.concat([X, y], axis=1), 
            target_col, 
            task_type='classification',
            optimization_params=optimization_params
        )
    else:
        trainer = train_health_models(
            pd.concat([X, y], axis=1), 
            target_col, 
            task_type='classification'
        )
    
    return trainer, all_features

def main():
    """主训练流程"""
    logger.info("🍎 Apple M2 Ultra 真实健康数据训练开始")
    logger.info("=" * 60)
    
    start_time = time.time()
    
    try:
        # 1. 加载数据集
        datasets = load_multiple_datasets()
        
        if not datasets:
            logger.error("❌ 没有找到可用的数据集")
            return
        
        # 2. 使用最大的数据集进行主要训练 (Health Metrics)
        if 'health_metrics' in datasets:
            logger.info("\n🔥 使用健康指标数据集进行主要训练...")
            df_main = datasets['health_metrics']
            
            # 预处理
            df_processed = preprocess_health_metrics_dataset(df_main)
            
            # 训练模型
            trainer, feature_names = train_on_health_metrics(df_processed)
            
            # 保存结果
            logger.info("💾 保存训练结果...")
            import joblib
            models_dir = Path("./models")
            models_dir.mkdir(exist_ok=True)
            
            # 保存最佳模型
            best_model = trainer.best_model
            joblib.dump(best_model, models_dir / "real_data_best_model_m2.pkl")
            joblib.dump(feature_names, models_dir / "real_data_features_m2.pkl")
            
            # 保存配置
            config = {
                'dataset': 'health_metrics',
                'samples': len(df_processed),
                'features': len(feature_names),
                'optimization': 'apple_m2_ultra',
                'task_type': 'classification'
            }
            joblib.dump(config, models_dir / "real_data_config_m2.pkl")
            
            # 生成报告
            training_report = trainer.generate_training_report()
            logger.info(f"\n📊 训练报告: {training_report}")
            
        end_time = time.time()
        total_time = end_time - start_time
        
        logger.info("\n🎉 真实数据训练完成!")
        logger.info(f"⏱️ 总耗时: {total_time:.2f}秒")
        logger.info(f"📁 模型保存在: ./models/")
        
    except Exception as e:
        logger.error(f"❌ 训练失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()