#!/usr/bin/env python3
"""
简化的健康助手API服务器 - 用于演示
"""

import pandas as pd
import numpy as np
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
import logging

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI应用
app = FastAPI(
    title="健康助手AI API",
    description="基于机器学习的健康风险评估服务",
    version="1.0.0"
)

# 全局变量存储模型
MODEL = None
SCALER = None
FEATURE_NAMES = []

class HealthData(BaseModel):
    """健康数据模型"""
    age: int = Field(..., ge=18, le=100, description="年龄")
    gender: str = Field(..., description="性别 (M/F)")
    height: float = Field(..., ge=140, le=220, description="身高 (cm)")
    weight: float = Field(..., ge=40, le=150, description="体重 (kg)")
    heart_rate: int = Field(..., ge=50, le=150, description="心率 (bpm)")
    systolic_bp: int = Field(..., ge=90, le=200, description="收缩压 (mmHg)")
    diastolic_bp: int = Field(..., ge=60, le=120, description="舒张压 (mmHg)")
    oxygen_saturation: float = Field(..., ge=85, le=100, description="血氧饱和度 (%)")
    body_temperature: float = Field(..., ge=35, le=39, description="体温 (°C)")
    glucose: int = Field(..., ge=70, le=300, description="血糖 (mg/dL)")
    respiratory_rate: int = Field(..., ge=10, le=30, description="呼吸频率 (次/分)")

class PredictionResponse(BaseModel):
    """预测响应模型"""
    risk_level: str
    confidence: float
    risk_score: float
    health_metrics: Dict[str, float]
    recommendations: List[str]

def load_model():
    """加载训练好的模型"""
    global MODEL, SCALER, FEATURE_NAMES
    
    try:
        MODEL = joblib.load("./models/best_model.pkl")
        SCALER = joblib.load("./models/feature_scaler.pkl")
        FEATURE_NAMES = joblib.load("./models/feature_names.pkl")
        logger.info("✅ 模型加载成功")
        return True
    except Exception as e:
        logger.error(f"❌ 模型加载失败: {e}")
        return False

def create_health_features(data: HealthData) -> pd.DataFrame:
    """创建健康特征"""
    # 转换为DataFrame
    df = pd.DataFrame([data.dict()])
    
    # 计算衍生特征
    df['bmi'] = df['weight'] / (df['height'] / 100) ** 2
    df['mean_arterial_pressure'] = (df['systolic_bp'] + 2 * df['diastolic_bp']) / 3
    df['pulse_pressure'] = df['systolic_bp'] - df['diastolic_bp']
    df['bp_ratio'] = df['systolic_bp'] / df['diastolic_bp']
    
    # 年龄分组
    age_groups = pd.cut(df['age'], bins=[0, 30, 50, 65, 100], labels=['young', 'middle', 'senior', 'elderly'])
    df['age_group'] = age_groups
    
    # BMI分类
    bmi_categories = pd.cut(df['bmi'], bins=[0, 18.5, 25, 30, 100], labels=['underweight', 'normal', 'overweight', 'obese'])
    df['bmi_category'] = bmi_categories
    
    # 血压分类
    conditions = [
        (df['systolic_bp'] < 120) & (df['diastolic_bp'] < 80),
        (df['systolic_bp'].between(120, 129)) & (df['diastolic_bp'] < 80),
        (df['systolic_bp'].between(130, 139)) | (df['diastolic_bp'].between(80, 89)),
        (df['systolic_bp'] >= 140) | (df['diastolic_bp'] >= 90)
    ]
    choices = ['normal', 'elevated', 'stage1', 'stage2']
    df['bp_category'] = np.select(conditions, choices, default='unknown')
    
    # 心率分类
    hr_categories = pd.cut(df['heart_rate'], bins=[0, 60, 100, 200], labels=['low', 'normal', 'high'])
    df['hr_category'] = hr_categories
    
    # 血糖分类
    glucose_categories = pd.cut(df['glucose'], bins=[0, 100, 125, 500], labels=['normal', 'prediabetic', 'diabetic'])
    df['glucose_category'] = glucose_categories
    
    # 健康风险评分
    risk_score = 0
    risk_score += np.where(df['age'] >= 65, 2, np.where(df['age'] >= 45, 1, 0))
    risk_score += np.where(df['bmi'] >= 30, 2, np.where(df['bmi'] >= 25, 1, 0))
    risk_score += np.where((df['systolic_bp'] >= 140) | (df['diastolic_bp'] >= 90), 2,
                  np.where((df['systolic_bp'] >= 130) | (df['diastolic_bp'] >= 80), 1, 0))
    risk_score += np.where(df['glucose'] >= 126, 2, np.where(df['glucose'] >= 100, 1, 0))
    risk_score += np.where((df['heart_rate'] < 60) | (df['heart_rate'] > 100), 1, 0)
    
    df['health_risk_score'] = risk_score
    
    return df

def prepare_features_for_prediction(df: pd.DataFrame) -> np.ndarray:
    """准备用于预测的特征"""
    # 编码分类特征
    categorical_features = ['gender', 'age_group', 'bmi_category', 'bp_category', 'hr_category', 'glucose_category']
    
    for cat_feature in categorical_features:
        if cat_feature in df.columns:
            dummies = pd.get_dummies(df[cat_feature], prefix=cat_feature, drop_first=True)
            df = pd.concat([df, dummies], axis=1)
    
    # 确保所有特征都存在
    X = pd.DataFrame(index=df.index)
    for feature in FEATURE_NAMES:
        if feature in df.columns:
            X[feature] = df[feature]
        else:
            X[feature] = 0
    
    return X.values

def generate_recommendations(data: HealthData, risk_level: str) -> List[str]:
    """生成健康建议"""
    recommendations = []
    
    # 基础建议
    if risk_level == "低风险":
        recommendations.extend([
            "保持当前健康状态",
            "定期进行体检",
            "坚持均衡饮食和适量运动"
        ])
    elif risk_level == "中风险":
        recommendations.extend([
            "建议咨询医生进行详细检查",
            "注意监测关键生理指标",
            "适当调整生活方式"
        ])
    else:  # 高风险
        recommendations.extend([
            "建议立即就医进行专业评估",
            "密切监测生命体征",
            "遵医嘱进行治疗"
        ])
    
    # 针对性建议
    if data.systolic_bp > 140 or data.diastolic_bp > 90:
        recommendations.append("血压偏高，建议控制饮食盐分，增加有氧运动")
    
    if data.heart_rate > 100:
        recommendations.append("心率偏快，避免过度兴奋和剧烈运动")
    elif data.heart_rate < 60:
        recommendations.append("心率偏慢，如有胸闷气短请及时就医")
    
    bmi = data.weight / (data.height / 100) ** 2
    if bmi > 25:
        recommendations.append("体重超标，建议控制饮食并增加运动量")
    elif bmi < 18.5:
        recommendations.append("体重偏轻，建议加强营养摄入")
    
    if data.glucose > 126:
        recommendations.append("血糖偏高，建议控制糖分摄入，监测血糖")
    elif data.glucose < 70:
        recommendations.append("血糖偏低，注意及时补充糖分")
    
    return recommendations

@app.on_event("startup")
async def startup_event():
    """应用启动时加载模型"""
    success = load_model()
    if not success:
        logger.error("⚠️ 模型加载失败，API可能无法正常工作")

@app.get("/")
async def root():
    """根路径"""
    return {
        "message": "健康助手AI API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs"
    }

@app.get("/health")
async def health_check():
    """健康检查"""
    return {
        "status": "healthy" if MODEL is not None else "degraded",
        "model_loaded": MODEL is not None,
        "features_count": len(FEATURE_NAMES)
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_health_risk(data: HealthData):
    """健康风险预测"""
    if MODEL is None:
        raise HTTPException(status_code=503, detail="模型未加载")
    
    try:
        # 创建特征
        df = create_health_features(data)
        X = prepare_features_for_prediction(df)
        
        # 特征缩放
        X_scaled = SCALER.transform(X)
        
        # 预测
        prediction = MODEL.predict(X_scaled)[0]
        probabilities = MODEL.predict_proba(X_scaled)[0]
        
        # 风险等级
        risk_levels = ['低风险', '中风险', '高风险']
        risk_level = risk_levels[prediction]
        confidence = float(probabilities.max())
        
        # 健康指标
        bmi = data.weight / (data.height / 100) ** 2
        map_pressure = (data.systolic_bp + 2 * data.diastolic_bp) / 3
        
        health_metrics = {
            "bmi": round(bmi, 2),
            "mean_arterial_pressure": round(map_pressure, 1),
            "pulse_pressure": data.systolic_bp - data.diastolic_bp,
            "health_risk_score": float(df['health_risk_score'].iloc[0])
        }
        
        # 生成建议
        recommendations = generate_recommendations(data, risk_level)
        
        return PredictionResponse(
            risk_level=risk_level,
            confidence=confidence,
            risk_score=float(df['health_risk_score'].iloc[0]),
            health_metrics=health_metrics,
            recommendations=recommendations
        )
        
    except Exception as e:
        logger.error(f"预测错误: {e}")
        raise HTTPException(status_code=500, detail=f"预测失败: {str(e)}")

@app.get("/test")
async def test_prediction():
    """测试预测接口"""
    test_data = HealthData(
        age=35,
        gender="M",
        height=175,
        weight=70,
        heart_rate=75,
        systolic_bp=120,
        diastolic_bp=80,
        oxygen_saturation=98,
        body_temperature=36.5,
        glucose=90,
        respiratory_rate=16
    )
    
    result = await predict_health_risk(test_data)
    return {
        "test_input": test_data.dict(),
        "prediction_result": result.dict()
    }

if __name__ == "__main__":
    import uvicorn
    logger.info("🚀 启动健康助手API服务器...")
    uvicorn.run(app, host="0.0.0.0", port=8000)