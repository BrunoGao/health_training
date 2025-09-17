#!/usr/bin/env python3
"""
健康助手AI演示脚本 - 使用模拟数据展示完整训练流程
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def generate_synthetic_health_data(n_samples=1000):
    """生成模拟健康数据"""
    logger.info(f"🔄 生成 {n_samples} 条模拟健康数据...")
    
    np.random.seed(42)
    
    # 基础人口统计信息
    age = np.random.normal(45, 15, n_samples).clip(18, 80)
    gender = np.random.choice(['M', 'F'], n_samples)
    height = np.where(gender == 'M', 
                     np.random.normal(175, 8, n_samples),  # 男性身高
                     np.random.normal(162, 7, n_samples))  # 女性身高
    
    # 基于年龄和性别的体重
    bmi_base = np.random.normal(24, 4, n_samples).clip(18, 35)
    weight = bmi_base * (height / 100) ** 2
    
    # 生理指标（基于年龄相关性）
    age_factor = (age - 18) / (80 - 18)  # 归一化年龄因子
    
    # 心率 (随年龄略有变化)
    heart_rate = np.random.normal(75 - age_factor * 10, 12, n_samples).clip(50, 120)
    
    # 血压 (随年龄增加)
    systolic_bp = np.random.normal(120 + age_factor * 20, 15, n_samples).clip(90, 180)
    diastolic_bp = np.random.normal(80 + age_factor * 10, 10, n_samples).clip(60, 110)
    
    # 确保收缩压 > 舒张压
    diastolic_bp = np.minimum(diastolic_bp, systolic_bp - 10)
    
    # 血氧饱和度
    oxygen_saturation = np.random.normal(98, 2, n_samples).clip(88, 100)
    
    # 体温
    body_temperature = np.random.normal(36.5, 0.5, n_samples).clip(35.5, 38.0)
    
    # 血糖 (随年龄和BMI增加)
    glucose = np.random.normal(90 + age_factor * 20 + (bmi_base - 22) * 2, 15, n_samples).clip(70, 200)
    
    # 呼吸频率
    respiratory_rate = np.random.normal(16, 3, n_samples).clip(12, 25)
    
    # 创建DataFrame
    data = pd.DataFrame({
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
    
    logger.info("✅ 模拟数据生成完成")
    return data

def create_health_features(df):
    """创建健康特征"""
    logger.info("⚙️ 创建健康特征...")
    
    df_features = df.copy()
    
    # BMI
    df_features['bmi'] = df_features['weight'] / (df_features['height'] / 100) ** 2
    
    # 平均动脉压
    df_features['mean_arterial_pressure'] = (df_features['systolic_bp'] + 2 * df_features['diastolic_bp']) / 3
    
    # 脉压差
    df_features['pulse_pressure'] = df_features['systolic_bp'] - df_features['diastolic_bp']
    
    # 血压比值
    df_features['bp_ratio'] = df_features['systolic_bp'] / df_features['diastolic_bp']
    
    # 年龄分组
    df_features['age_group'] = pd.cut(df_features['age'], 
                                    bins=[0, 30, 50, 65, 100],
                                    labels=['young', 'middle', 'senior', 'elderly'])
    
    # BMI分类
    df_features['bmi_category'] = pd.cut(df_features['bmi'],
                                       bins=[0, 18.5, 25, 30, 100],
                                       labels=['underweight', 'normal', 'overweight', 'obese'])
    
    # 血压分类
    conditions = [
        (df_features['systolic_bp'] < 120) & (df_features['diastolic_bp'] < 80),
        (df_features['systolic_bp'].between(120, 129)) & (df_features['diastolic_bp'] < 80),
        (df_features['systolic_bp'].between(130, 139)) | (df_features['diastolic_bp'].between(80, 89)),
        (df_features['systolic_bp'] >= 140) | (df_features['diastolic_bp'] >= 90)
    ]
    choices = ['normal', 'elevated', 'stage1', 'stage2']
    df_features['bp_category'] = np.select(conditions, choices, default='unknown')
    
    # 心率分类
    df_features['hr_category'] = pd.cut(df_features['heart_rate'],
                                      bins=[0, 60, 100, 200],
                                      labels=['low', 'normal', 'high'])
    
    # 血糖分类
    df_features['glucose_category'] = pd.cut(df_features['glucose'],
                                           bins=[0, 100, 125, 500],
                                           labels=['normal', 'prediabetic', 'diabetic'])
    
    # 健康风险评分
    risk_score = 0
    
    # 年龄风险
    risk_score += np.where(df_features['age'] >= 65, 2,
                  np.where(df_features['age'] >= 45, 1, 0))
    
    # BMI风险
    risk_score += np.where(df_features['bmi'] >= 30, 2,
                  np.where(df_features['bmi'] >= 25, 1, 0))
    
    # 血压风险
    risk_score += np.where((df_features['systolic_bp'] >= 140) | (df_features['diastolic_bp'] >= 90), 2,
                  np.where((df_features['systolic_bp'] >= 130) | (df_features['diastolic_bp'] >= 80), 1, 0))
    
    # 血糖风险
    risk_score += np.where(df_features['glucose'] >= 126, 2,
                  np.where(df_features['glucose'] >= 100, 1, 0))
    
    # 心率风险
    risk_score += np.where((df_features['heart_rate'] < 60) | (df_features['heart_rate'] > 100), 1, 0)
    
    df_features['health_risk_score'] = risk_score
    
    # 健康等级分类
    df_features['health_level'] = pd.cut(df_features['health_risk_score'],
                                       bins=[-1, 2, 5, 20],
                                       labels=[0, 1, 2])  # 0: 低风险, 1: 中风险, 2: 高风险
    
    logger.info("✅ 健康特征创建完成")
    return df_features

def prepare_training_data(df):
    """准备训练数据"""
    logger.info("📊 准备训练数据...")
    
    # 选择数值特征用于训练
    numeric_features = [
        'age', 'height', 'weight', 'heart_rate', 'systolic_bp', 'diastolic_bp',
        'oxygen_saturation', 'body_temperature', 'glucose', 'respiratory_rate',
        'bmi', 'mean_arterial_pressure', 'pulse_pressure', 'bp_ratio',
        'health_risk_score'
    ]
    
    # 编码分类特征
    categorical_features = ['gender', 'age_group', 'bmi_category', 'bp_category', 'hr_category', 'glucose_category']
    
    df_encoded = df.copy()
    
    # One-hot编码分类特征
    for cat_feature in categorical_features:
        if cat_feature in df_encoded.columns:
            dummies = pd.get_dummies(df_encoded[cat_feature], prefix=cat_feature, drop_first=True)
            df_encoded = pd.concat([df_encoded, dummies], axis=1)
    
    # 选择最终特征
    all_features = numeric_features + [col for col in df_encoded.columns if any(cat in col for cat in categorical_features) and col not in categorical_features]
    
    X = df_encoded[all_features]
    y = df_encoded['health_level']
    
    # 移除缺失值
    mask = ~(X.isnull().any(axis=1) | y.isnull())
    X = X[mask]
    y = y[mask]
    
    logger.info(f"📈 特征数量: {X.shape[1]}")
    logger.info(f"📊 样本数量: {X.shape[0]}")
    logger.info(f"🎯 目标分布: {y.value_counts().to_dict()}")
    
    return X, y, all_features

def train_models(X, y, feature_names):
    """训练模型"""
    logger.info("🤖 开始模型训练...")
    
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import classification_report, accuracy_score
    
    # 数据划分
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 特征标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {}
    results = {}
    
    # 随机森林
    logger.info("  训练随机森林...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train_scaled, y_train)
    rf_pred = rf.predict(X_test_scaled)
    rf_accuracy = accuracy_score(y_test, rf_pred)
    
    models['RandomForest'] = rf
    results['RandomForest'] = {
        'accuracy': rf_accuracy,
        'predictions': rf_pred
    }
    
    logger.info(f"    随机森林准确率: {rf_accuracy:.4f}")
    
    # 逻辑回归
    logger.info("  训练逻辑回归...")
    lr = LogisticRegression(random_state=42, max_iter=1000)
    lr.fit(X_train_scaled, y_train)
    lr_pred = lr.predict(X_test_scaled)
    lr_accuracy = accuracy_score(y_test, lr_pred)
    
    models['LogisticRegression'] = lr
    results['LogisticRegression'] = {
        'accuracy': lr_accuracy,
        'predictions': lr_pred
    }
    
    logger.info(f"    逻辑回归准确率: {lr_accuracy:.4f}")
    
    # 选择最佳模型
    best_model_name = max(results.keys(), key=lambda k: results[k]['accuracy'])
    best_model = models[best_model_name]
    best_accuracy = results[best_model_name]['accuracy']
    
    logger.info(f"🏆 最佳模型: {best_model_name} (准确率: {best_accuracy:.4f})")
    
    # 详细评估报告
    best_pred = results[best_model_name]['predictions']
    logger.info("\n📊 详细分类报告:")
    print(classification_report(y_test, best_pred, target_names=['低风险', '中风险', '高风险']))
    
    # 特征重要性
    if hasattr(best_model, 'feature_importances_'):
        importance = best_model.feature_importances_
        feature_importance = list(zip(feature_names, importance))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        logger.info("\n🔍 特征重要性 (前10):")
        for i, (feature, imp) in enumerate(feature_importance[:10]):
            logger.info(f"  {i+1}. {feature}: {imp:.4f}")
    
    return {
        'best_model': best_model,
        'best_model_name': best_model_name,
        'scaler': scaler,
        'feature_names': feature_names,
        'test_data': (X_test_scaled, y_test),
        'results': results
    }

def save_model_artifacts(training_results):
    """保存模型文件"""
    logger.info("💾 保存模型文件...")
    
    models_dir = Path("./models")
    models_dir.mkdir(exist_ok=True)
    
    import joblib
    
    # 保存最佳模型
    joblib.dump(training_results['best_model'], models_dir / "best_model.pkl")
    
    # 保存特征缩放器
    joblib.dump(training_results['scaler'], models_dir / "feature_scaler.pkl")
    
    # 保存特征名称
    joblib.dump(training_results['feature_names'], models_dir / "feature_names.pkl")
    
    # 保存配置
    config = {
        'task_type': 'classification',
        'best_model_name': training_results['best_model_name'],
        'feature_count': len(training_results['feature_names'])
    }
    joblib.dump(config, models_dir / "training_config.pkl")
    
    logger.info(f"✅ 模型文件已保存到: {models_dir}")

def create_sample_predictions():
    """创建示例预测"""
    logger.info("🔮 创建示例预测...")
    
    import joblib
    
    try:
        # 加载模型
        model = joblib.load("./models/best_model.pkl")
        scaler = joblib.load("./models/feature_scaler.pkl")
        feature_names = joblib.load("./models/feature_names.pkl")
        
        # 创建示例数据（包含性别信息）
        sample_data = {
            'age': 35,
            'gender': 'M',  # 添加性别信息
            'height': 170,
            'weight': 70,
            'heart_rate': 75,
            'systolic_bp': 120,
            'diastolic_bp': 80,
            'oxygen_saturation': 98,
            'body_temperature': 36.5,
            'glucose': 90,
            'respiratory_rate': 16
        }
        
        # 创建特征
        sample_df = pd.DataFrame([sample_data])
        sample_features = create_health_features(sample_df)
        
        # 编码分类特征 (与训练时相同的处理)
        categorical_features = ['gender', 'age_group', 'bmi_category', 'bp_category', 'hr_category', 'glucose_category']
        
        for cat_feature in categorical_features:
            if cat_feature in sample_features.columns:
                dummies = pd.get_dummies(sample_features[cat_feature], prefix=cat_feature, drop_first=True)
                sample_features = pd.concat([sample_features, dummies], axis=1)
        
        # 确保所有特征都存在，缺失的用0填充
        X_sample = pd.DataFrame(index=sample_features.index)
        for feature in feature_names:
            if feature in sample_features.columns:
                X_sample[feature] = sample_features[feature]
            else:
                X_sample[feature] = 0
        
        # 特征缩放
        X_sample_scaled = scaler.transform(X_sample)
        
        # 预测
        prediction = model.predict(X_sample_scaled)[0]
        prediction_proba = model.predict_proba(X_sample_scaled)[0]
        
        risk_levels = ['低风险', '中风险', '高风险']
        predicted_risk = risk_levels[prediction]
        confidence = prediction_proba.max()
        
        logger.info("📋 示例预测结果:")
        logger.info(f"  输入数据: {sample_data}")
        logger.info(f"  预测风险: {predicted_risk}")
        logger.info(f"  置信度: {confidence:.3f}")
        logger.info(f"  概率分布: {dict(zip(risk_levels, prediction_proba.round(3)))}")
        
        # 创建更多测试案例
        test_cases = [
            {'name': '健康年轻人', 'age': 25, 'gender': 'F', 'height': 165, 'weight': 55, 'heart_rate': 70, 
             'systolic_bp': 110, 'diastolic_bp': 70, 'oxygen_saturation': 99, 'body_temperature': 36.5, 
             'glucose': 85, 'respiratory_rate': 15},
            {'name': '高风险中年人', 'age': 55, 'gender': 'M', 'height': 175, 'weight': 90, 'heart_rate': 85, 
             'systolic_bp': 150, 'diastolic_bp': 95, 'oxygen_saturation': 96, 'body_temperature': 36.8, 
             'glucose': 140, 'respiratory_rate': 18},
            {'name': '老年人', 'age': 70, 'gender': 'F', 'height': 160, 'weight': 65, 'heart_rate': 75, 
             'systolic_bp': 135, 'diastolic_bp': 85, 'oxygen_saturation': 97, 'body_temperature': 36.4, 
             'glucose': 110, 'respiratory_rate': 17}
        ]
        
        logger.info("\n🧪 多案例预测测试:")
        for test_case in test_cases:
            name = test_case.pop('name')
            test_df = pd.DataFrame([test_case])
            test_features = create_health_features(test_df)
            
            # 编码分类特征
            for cat_feature in categorical_features:
                if cat_feature in test_features.columns:
                    dummies = pd.get_dummies(test_features[cat_feature], prefix=cat_feature, drop_first=True)
                    test_features = pd.concat([test_features, dummies], axis=1)
            
            # 准备特征
            X_test = pd.DataFrame(index=test_features.index)
            for feature in feature_names:
                if feature in test_features.columns:
                    X_test[feature] = test_features[feature]
                else:
                    X_test[feature] = 0
            
            X_test_scaled = scaler.transform(X_test)
            test_pred = model.predict(X_test_scaled)[0]
            test_proba = model.predict_proba(X_test_scaled)[0]
            
            logger.info(f"  {name}: {risk_levels[test_pred]} (置信度: {test_proba.max():.3f})")
        
    except Exception as e:
        logger.error(f"❌ 预测失败: {e}")
        import traceback
        traceback.print_exc()

def main():
    """主函数"""
    logger.info("🚀 健康助手AI演示开始")
    logger.info("="*60)
    
    try:
        # 步骤1: 生成模拟数据
        df = generate_synthetic_health_data(1000)
        
        # 步骤2: 创建特征
        df_features = create_health_features(df)
        
        # 步骤3: 准备训练数据
        X, y, feature_names = prepare_training_data(df_features)
        
        # 步骤4: 训练模型
        training_results = train_models(X, y, feature_names)
        
        # 步骤5: 保存模型
        save_model_artifacts(training_results)
        
        # 步骤6: 示例预测
        create_sample_predictions()
        
        logger.info("\n" + "🎉" * 20)
        logger.info("🎉 健康助手AI演示完成！")
        logger.info("🎉" * 20)
        
        return True
        
    except Exception as e:
        logger.error(f"❌ 演示失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    main()