#!/usr/bin/env python3
"""
Apple M2 Ultra 优化版健康助手AI演示脚本
"""

import sys
import time
from pathlib import Path
import pandas as pd
import numpy as np
import logging
import warnings
warnings.filterwarnings('ignore')

# 添加src目录到路径
sys.path.append(str(Path(__file__).parent / "src"))

# 导入M2优化模块
try:
    from m2_ultra_optimizer import setup_m2_ultra_optimization, m2_ultra_optimized
except ImportError as e:
    print(f"❌ 导入M2优化模块失败: {e}")
    sys.exit(1)

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 初始化M2 Ultra优化
optimizer = setup_m2_ultra_optimization()

@m2_ultra_optimized
def generate_large_synthetic_data(n_samples=50000, optimization_params=None):
    """生成大规模模拟健康数据 - M2 Ultra优化版"""
    logger.info(f"🔥 使用M2 Ultra优化生成 {n_samples:,} 条健康数据...")
    
    # 利用优化参数
    chunk_size = optimization_params.get('chunk_size', 25000) if optimization_params else 25000
    
    start_time = time.time()
    
    # 分块生成数据以优化内存使用
    chunks = []
    num_chunks = (n_samples + chunk_size - 1) // chunk_size
    
    for i in range(num_chunks):
        chunk_start = i * chunk_size
        chunk_size_actual = min(chunk_size, n_samples - chunk_start)
        
        logger.info(f"  生成数据块 {i+1}/{num_chunks} ({chunk_size_actual:,} 条)")
        
        # 使用Apple Silicon优化的随机数生成
        np.random.seed(42 + i)
        
        # 基础人口统计
        age = np.random.normal(45, 15, chunk_size_actual).clip(18, 85)
        gender = np.random.choice(['M', 'F'], chunk_size_actual)
        
        # 利用向量化操作 (Apple Silicon的NEON优化)
        height = np.where(gender == 'M', 
                         np.random.normal(175, 8, chunk_size_actual),
                         np.random.normal(162, 7, chunk_size_actual))
        
        # BMI基础值
        bmi_base = np.random.normal(24, 4, chunk_size_actual).clip(18, 40)
        weight = bmi_base * (height / 100) ** 2
        
        # 年龄相关的生理变化
        age_factor = (age - 18) / (85 - 18)
        
        # 心血管指标 (向量化计算)
        heart_rate = np.random.normal(75 - age_factor * 8, 12, chunk_size_actual).clip(45, 130)
        systolic_bp = np.random.normal(115 + age_factor * 25, 16, chunk_size_actual).clip(85, 200)
        diastolic_bp = np.random.normal(75 + age_factor * 12, 11, chunk_size_actual).clip(55, 120)
        
        # 确保血压合理性
        diastolic_bp = np.minimum(diastolic_bp, systolic_bp - 15)
        
        # 其他生理指标
        oxygen_saturation = np.random.normal(98 - age_factor * 2, 2.5, chunk_size_actual).clip(85, 100)
        body_temperature = np.random.normal(36.6, 0.4, chunk_size_actual).clip(35.2, 38.5)
        respiratory_rate = np.random.normal(16 + age_factor * 2, 3, chunk_size_actual).clip(10, 28)
        
        # 代谢指标
        glucose_base = 85 + age_factor * 15 + (bmi_base - 22) * 2
        glucose = np.random.normal(glucose_base, 18, chunk_size_actual).clip(65, 250)
        
        # 创建数据块DataFrame
        chunk_df = pd.DataFrame({
            'age': age.astype(int),
            'gender': gender,
            'height': height.round(1),
            'weight': weight.round(1),
            'heart_rate': heart_rate.round(0).astype(int),
            'systolic_bp': systolic_bp.round(0).astype(int),
            'diastolic_bp': diastolic_bp.round(0).astype(int),
            'oxygen_saturation': oxygen_saturation.round(1),
            'body_temperature': body_temperature.round(1),
            'glucose': glucose.round(0).astype(int),
            'respiratory_rate': respiratory_rate.round(0).astype(int)
        })
        
        chunks.append(chunk_df)
    
    # 高效合并数据块
    logger.info("🔄 合并数据块...")
    df = pd.concat(chunks, ignore_index=True)
    
    generation_time = time.time() - start_time
    logger.info(f"✅ 数据生成完成，耗时: {generation_time:.2f}秒")
    logger.info(f"📊 生成速度: {n_samples/generation_time:,.0f} 条/秒")
    
    return df

@m2_ultra_optimized
def create_advanced_features(df, optimization_params=None):
    """创建高级医学特征 - M2 Ultra优化版"""
    logger.info("⚙️ 创建高级医学特征（M2优化版）...")
    start_time = time.time()
    
    df_features = df.copy()
    
    # 使用向量化操作进行特征工程
    logger.info("  计算身体成分指标...")
    df_features['bmi'] = df_features['weight'] / (df_features['height'] / 100) ** 2
    df_features['body_surface_area'] = 0.007184 * (df_features['weight'] ** 0.425) * (df_features['height'] ** 0.725)
    
    # 心血管指标
    logger.info("  计算心血管指标...")
    df_features['mean_arterial_pressure'] = (df_features['systolic_bp'] + 2 * df_features['diastolic_bp']) / 3
    df_features['pulse_pressure'] = df_features['systolic_bp'] - df_features['diastolic_bp']
    df_features['bp_ratio'] = df_features['systolic_bp'] / df_features['diastolic_bp']
    df_features['rate_pressure_product'] = df_features['heart_rate'] * df_features['systolic_bp']
    
    # 代谢指标
    logger.info("  计算代谢指标...")
    # 基础代谢率 (Harris-Benedict方程)
    bmr_male = 88.362 + (13.397 * df_features['weight']) + (4.799 * df_features['height']) - (5.677 * df_features['age'])
    bmr_female = 447.593 + (9.247 * df_features['weight']) + (3.098 * df_features['height']) - (4.330 * df_features['age'])
    df_features['bmr'] = np.where(df_features['gender'] == 'M', bmr_male, bmr_female)
    
    # 风险分层
    logger.info("  计算风险分层...")
    
    # 年龄风险
    age_risk = np.where(df_features['age'] >= 70, 3,
               np.where(df_features['age'] >= 60, 2,
               np.where(df_features['age'] >= 45, 1, 0)))
    
    # BMI风险
    bmi_risk = np.where(df_features['bmi'] >= 35, 3,
               np.where(df_features['bmi'] >= 30, 2,
               np.where(df_features['bmi'] >= 25, 1, 0)))
    
    # 血压风险
    bp_risk = np.where((df_features['systolic_bp'] >= 180) | (df_features['diastolic_bp'] >= 110), 4,
              np.where((df_features['systolic_bp'] >= 160) | (df_features['diastolic_bp'] >= 100), 3,
              np.where((df_features['systolic_bp'] >= 140) | (df_features['diastolic_bp'] >= 90), 2,
              np.where((df_features['systolic_bp'] >= 130) | (df_features['diastolic_bp'] >= 80), 1, 0))))
    
    # 血糖风险
    glucose_risk = np.where(df_features['glucose'] >= 200, 3,
                   np.where(df_features['glucose'] >= 126, 2,
                   np.where(df_features['glucose'] >= 100, 1, 0)))
    
    # 心率风险
    hr_risk = np.where((df_features['heart_rate'] < 50) | (df_features['heart_rate'] > 110), 2,
              np.where((df_features['heart_rate'] < 60) | (df_features['heart_rate'] > 100), 1, 0))
    
    # 血氧风险
    o2_risk = np.where(df_features['oxygen_saturation'] < 90, 3,
              np.where(df_features['oxygen_saturation'] < 95, 2,
              np.where(df_features['oxygen_saturation'] < 97, 1, 0)))
    
    # 综合风险评分
    df_features['cardiovascular_risk'] = bp_risk + hr_risk + age_risk
    df_features['metabolic_risk'] = glucose_risk + bmi_risk + age_risk
    df_features['respiratory_risk'] = o2_risk
    df_features['overall_risk'] = age_risk + bmi_risk + bp_risk + glucose_risk + hr_risk + o2_risk
    
    # 创建分类目标
    df_features['health_level'] = pd.cut(df_features['overall_risk'],
                                       bins=[-1, 3, 7, 12, 25],
                                       labels=[0, 1, 2, 3])  # 低、中、高、极高风险
    
    # 分类特征编码
    logger.info("  编码分类特征...")
    
    # 年龄组
    df_features['age_group'] = pd.cut(df_features['age'], 
                                    bins=[0, 30, 45, 60, 75, 100],
                                    labels=['young', 'adult', 'middle', 'senior', 'elderly'])
    
    # BMI分类
    df_features['bmi_category'] = pd.cut(df_features['bmi'],
                                       bins=[0, 18.5, 25, 30, 35, 50],
                                       labels=['underweight', 'normal', 'overweight', 'obese1', 'obese2'])
    
    # 血压分类 (AHA标准)
    bp_conditions = [
        (df_features['systolic_bp'] < 120) & (df_features['diastolic_bp'] < 80),
        (df_features['systolic_bp'].between(120, 129)) & (df_features['diastolic_bp'] < 80),
        (df_features['systolic_bp'].between(130, 139)) | (df_features['diastolic_bp'].between(80, 89)),
        (df_features['systolic_bp'].between(140, 179)) | (df_features['diastolic_bp'].between(90, 119)),
        (df_features['systolic_bp'] >= 180) | (df_features['diastolic_bp'] >= 120)
    ]
    bp_labels = ['normal', 'elevated', 'stage1', 'stage2', 'crisis']
    df_features['bp_category'] = pd.Series(np.select(bp_conditions, bp_labels, default='unknown'), 
                                         index=df_features.index)
    
    processing_time = time.time() - start_time
    logger.info(f"✅ 特征工程完成，耗时: {processing_time:.2f}秒")
    logger.info(f"📊 最终特征数: {df_features.shape[1]}")
    
    return df_features

@m2_ultra_optimized  
def train_optimized_models(X, y, feature_names, optimization_params=None):
    """训练M2 Ultra优化的模型"""
    logger.info("🤖 开始M2 Ultra优化模型训练...")
    start_time = time.time()
    
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import classification_report, accuracy_score
    import xgboost as xgb
    
    # 获取优化参数
    n_jobs = optimization_params.get('n_jobs', -1) if optimization_params else -1
    
    # 数据划分
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 特征标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {}
    results = {}
    
    # 随机森林 (使用所有CPU核心)
    logger.info("  训练随机森林 (M2优化)...")
    rf_params = {
        'n_estimators': 200,  # M2 Ultra可以处理更多树
        'max_depth': None,
        'min_samples_split': 2,
        'min_samples_leaf': 1,
        'n_jobs': n_jobs,
        'random_state': 42
    }
    
    rf = RandomForestClassifier(**rf_params)
    rf_start = time.time()
    rf.fit(X_train_scaled, y_train)
    rf_train_time = time.time() - rf_start
    
    rf_pred = rf.predict(X_test_scaled)
    rf_accuracy = accuracy_score(y_test, rf_pred)
    
    models['RandomForest_M2'] = rf
    results['RandomForest_M2'] = {
        'accuracy': rf_accuracy,
        'train_time': rf_train_time,
        'predictions': rf_pred
    }
    
    logger.info(f"    随机森林: 准确率={rf_accuracy:.4f}, 训练时间={rf_train_time:.2f}秒")
    
    # XGBoost (Apple Silicon优化)
    logger.info("  训练XGBoost (Apple Silicon原生)...")
    xgb_params = {
        'n_estimators': 300,
        'max_depth': 6,
        'learning_rate': 0.1,
        'subsample': 0.9,
        'colsample_bytree': 0.9,
        'n_jobs': n_jobs,
        'random_state': 42,
        'tree_method': 'hist',  # Apple Silicon优化
        'objective': 'multi:softprob',
        'eval_metric': 'mlogloss'
    }
    
    xgb_model = xgb.XGBClassifier(**xgb_params)
    xgb_start = time.time()
    xgb_model.fit(X_train_scaled, y_train, 
                  eval_set=[(X_test_scaled, y_test)], 
                  verbose=False)
    xgb_train_time = time.time() - xgb_start
    
    xgb_pred = xgb_model.predict(X_test_scaled)
    xgb_accuracy = accuracy_score(y_test, xgb_pred)
    
    models['XGBoost_M2'] = xgb_model
    results['XGBoost_M2'] = {
        'accuracy': xgb_accuracy,
        'train_time': xgb_train_time,
        'predictions': xgb_pred
    }
    
    logger.info(f"    XGBoost: 准确率={xgb_accuracy:.4f}, 训练时间={xgb_train_time:.2f}秒")
    
    # 逻辑回归 (作为基线)
    logger.info("  训练逻辑回归...")
    lr = LogisticRegression(random_state=42, max_iter=1000, n_jobs=n_jobs)
    lr_start = time.time()
    lr.fit(X_train_scaled, y_train)
    lr_train_time = time.time() - lr_start
    
    lr_pred = lr.predict(X_test_scaled)
    lr_accuracy = accuracy_score(y_test, lr_pred)
    
    models['LogisticRegression'] = lr
    results['LogisticRegression'] = {
        'accuracy': lr_accuracy,
        'train_time': lr_train_time,
        'predictions': lr_pred
    }
    
    logger.info(f"    逻辑回归: 准确率={lr_accuracy:.4f}, 训练时间={lr_train_time:.2f}秒")
    
    # 选择最佳模型
    best_model_name = max(results.keys(), key=lambda k: results[k]['accuracy'])
    best_model = models[best_model_name]
    best_accuracy = results[best_model_name]['accuracy']
    
    total_train_time = time.time() - start_time
    
    logger.info(f"\n🏆 最佳模型: {best_model_name}")
    logger.info(f"📈 准确率: {best_accuracy:.4f}")
    logger.info(f"⏱️ 总训练时间: {total_train_time:.2f}秒")
    
    # 性能总结
    logger.info("\n📊 M2 Ultra性能总结:")
    total_samples = len(X_train) + len(X_test)
    training_speed = total_samples / total_train_time
    logger.info(f"  数据处理速度: {training_speed:,.0f} 样本/秒")
    logger.info(f"  并行度: {n_jobs} 核心")
    logger.info(f"  内存使用: {optimization_params.get('memory_fraction', 0.8):.1%}")
    
    return {
        'best_model': best_model,
        'best_model_name': best_model_name,
        'scaler': scaler,
        'feature_names': feature_names,
        'test_data': (X_test_scaled, y_test),
        'results': results,
        'performance_metrics': {
            'total_samples': total_samples,
            'training_speed': training_speed,
            'total_time': total_train_time
        }
    }

def main():
    """主函数"""
    logger.info("🍎 Apple M2 Ultra 健康助手AI优化演示")
    logger.info("="*60)
    
    try:
        # 生成大规模数据
        df = generate_large_synthetic_data(50000)  # 5万条数据
        
        # 创建高级特征
        df_features = create_advanced_features(df)
        
        # 准备训练数据
        logger.info("📊 准备训练数据...")
        
        # 选择数值特征
        numeric_features = [
            'age', 'height', 'weight', 'heart_rate', 'systolic_bp', 'diastolic_bp',
            'oxygen_saturation', 'body_temperature', 'glucose', 'respiratory_rate',
            'bmi', 'body_surface_area', 'mean_arterial_pressure', 'pulse_pressure', 
            'bp_ratio', 'rate_pressure_product', 'bmr', 'cardiovascular_risk', 
            'metabolic_risk', 'respiratory_risk', 'overall_risk'
        ]
        
        # 编码分类特征
        categorical_features = ['gender', 'age_group', 'bmi_category', 'bp_category']
        
        for cat_feature in categorical_features:
            if cat_feature in df_features.columns:
                dummies = pd.get_dummies(df_features[cat_feature], prefix=cat_feature, drop_first=True)
                df_features = pd.concat([df_features, dummies], axis=1)
        
        # 选择最终特征
        all_features = numeric_features + [col for col in df_features.columns 
                                         if any(cat in col for cat in categorical_features) 
                                         and col not in categorical_features]
        
        X = df_features[all_features].fillna(0)
        y = df_features['health_level']
        
        # 移除缺失值
        mask = ~(X.isnull().any(axis=1) | y.isnull())
        X = X[mask]
        y = y[mask]
        
        logger.info(f"📈 最终训练数据: {X.shape[0]:,} 样本, {X.shape[1]} 特征")
        logger.info(f"🎯 目标分布: {y.value_counts().sort_index().to_dict()}")
        
        # 训练模型
        training_results = train_optimized_models(X, y, all_features)
        
        # 保存模型
        logger.info("💾 保存M2优化模型...")
        import joblib
        models_dir = Path("./models")
        models_dir.mkdir(exist_ok=True)
        
        joblib.dump(training_results['best_model'], models_dir / "best_model_m2.pkl")
        joblib.dump(training_results['scaler'], models_dir / "feature_scaler_m2.pkl")
        joblib.dump(training_results['feature_names'], models_dir / "feature_names_m2.pkl")
        
        config = {
            'task_type': 'classification',
            'best_model_name': training_results['best_model_name'],
            'feature_count': len(training_results['feature_names']),
            'optimization': 'apple_m2_ultra',
            'performance_metrics': training_results['performance_metrics']
        }
        joblib.dump(config, models_dir / "training_config_m2.pkl")
        
        logger.info("\n🎉 M2 Ultra优化训练完成！")
        logger.info(f"🚀 处理速度: {training_results['performance_metrics']['training_speed']:,.0f} 样本/秒")
        logger.info(f"📁 模型文件保存在: {models_dir}")
        
    except Exception as e:
        logger.error(f"❌ 训练失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()