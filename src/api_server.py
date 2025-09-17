#!/usr/bin/env python3
"""
健康助手API服务器 - FastAPI部署接口
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from pathlib import Path
from typing import List, Dict, Optional, Union, Any
import logging
from datetime import datetime
import uvicorn
from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
import warnings
warnings.filterwarnings('ignore')

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent))

try:
    from feature_engineering import MedicalFeatureEngineer
    from model_training import HealthClassificationNet, HealthRegressionNet
except ImportError as e:
    logger.warning(f"⚠️ 导入本地模块失败: {e}")

# FastAPI应用初始化
app = FastAPI(
    title="健康助手AI API",
    description="基于机器学习的健康风险评估和预测服务",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应该限制具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局变量存储模型和配置
MODELS = {}
SCALERS = {}
FEATURE_NAMES = []
LABEL_ENCODER = None
FEATURE_ENGINEER = None
MODEL_CONFIG = {}

# Pydantic模型定义
class VitalSigns(BaseModel):
    """基础生理指标"""
    heart_rate: float = Field(..., ge=40, le=200, description="心率 (bpm)")
    systolic_bp: float = Field(..., ge=70, le=250, description="收缩压 (mmHg)")
    diastolic_bp: float = Field(..., ge=40, le=150, description="舒张压 (mmHg)")
    oxygen_saturation: float = Field(..., ge=70, le=100, description="血氧饱和度 (%)")
    body_temperature: float = Field(..., ge=35.0, le=42.0, description="体温 (°C)")
    
    @validator('systolic_bp', 'diastolic_bp')
    def validate_blood_pressure(cls, v, values):
        if 'systolic_bp' in values and 'diastolic_bp' in values:
            if values['systolic_bp'] <= values['diastolic_bp']:
                raise ValueError('收缩压必须大于舒张压')
        return v

class ExtendedHealthData(VitalSigns):
    """扩展健康数据"""
    age: int = Field(..., ge=0, le=120, description="年龄")
    weight: float = Field(..., ge=30, le=300, description="体重 (kg)")
    height: float = Field(..., ge=100, le=250, description="身高 (cm)")
    gender: Optional[str] = Field(None, description="性别 (M/F)")
    glucose: Optional[float] = Field(None, ge=50, le=500, description="血糖 (mg/dL)")
    respiratory_rate: Optional[float] = Field(None, ge=8, le=40, description="呼吸频率 (次/分)")

class HealthPrediction(BaseModel):
    """健康预测结果"""
    risk_level: str = Field(..., description="风险等级")
    risk_score: float = Field(..., description="风险评分")
    confidence: float = Field(..., description="预测置信度")
    recommendations: List[str] = Field(..., description="健康建议")
    detailed_metrics: Dict[str, float] = Field(..., description="详细指标")

class ModelInfo(BaseModel):
    """模型信息"""
    model_name: str
    task_type: str
    feature_count: int
    model_version: str
    last_updated: str

class BatchPredictionRequest(BaseModel):
    """批量预测请求"""
    data: List[ExtendedHealthData]
    model_name: Optional[str] = None

class BatchPredictionResponse(BaseModel):
    """批量预测响应"""
    predictions: List[HealthPrediction]
    processed_count: int
    failed_count: int
    errors: List[str] = []

# 模型加载和管理
class ModelManager:
    """模型管理器"""
    
    def __init__(self, models_dir: str = "./models"):
        self.models_dir = Path(models_dir)
        self.models = {}
        self.scalers = {}
        self.feature_names = []
        self.label_encoder = None
        self.feature_engineer = None
        self.config = {}
        
    def load_models(self) -> bool:
        """加载所有模型和相关文件"""
        try:
            logger.info(f"🔄 开始加载模型，目录: {self.models_dir}")
            
            if not self.models_dir.exists():
                logger.error(f"❌ 模型目录不存在: {self.models_dir}")
                return False
            
            # 加载配置文件
            config_file = self.models_dir / "training_config.pkl"
            if config_file.exists():
                self.config = joblib.load(config_file)
                logger.info(f"✅ 配置文件加载成功: {self.config}")
            
            # 加载特征名称
            feature_names_file = self.models_dir / "feature_names.pkl"
            if feature_names_file.exists():
                self.feature_names = joblib.load(feature_names_file)
                logger.info(f"✅ 特征名称加载成功，数量: {len(self.feature_names)}")
            
            # 加载特征缩放器
            scaler_file = self.models_dir / "feature_scaler.pkl"
            if scaler_file.exists():
                self.scalers['default'] = joblib.load(scaler_file)
                logger.info("✅ 特征缩放器加载成功")
            
            # 加载标签编码器
            label_encoder_file = self.models_dir / "label_encoder.pkl"
            if label_encoder_file.exists():
                self.label_encoder = joblib.load(label_encoder_file)
                logger.info("✅ 标签编码器加载成功")
            
            # 加载最佳模型
            best_model_file = self.models_dir / "best_model.pkl"
            pytorch_model_file = self.models_dir / "best_model.pth"
            model_info_file = self.models_dir / "model_info.pkl"
            
            if best_model_file.exists():
                # Scikit-learn模型
                self.models['best'] = joblib.load(best_model_file)
                logger.info("✅ 最佳模型(sklearn)加载成功")
                
            elif pytorch_model_file.exists() and model_info_file.exists():
                # PyTorch模型
                model_info = joblib.load(model_info_file)
                
                if model_info.get('model_type') == 'neural_network':
                    input_size = model_info.get('input_size', len(self.feature_names))
                    task_type = model_info.get('task_type', 'classification')
                    
                    if task_type == 'classification':
                        # 假设输出大小，实际应该从配置中读取
                        output_size = 3  # 可以从配置文件中获取
                        model = HealthClassificationNet(input_size, [64, 32], output_size)
                    else:
                        model = HealthRegressionNet(input_size, [64, 32], 1)
                    
                    model.load_state_dict(torch.load(pytorch_model_file, map_location='cpu'))
                    model.eval()
                    self.models['best'] = model
                    logger.info("✅ 最佳模型(PyTorch)加载成功")
            
            # 初始化特征工程器
            self.feature_engineer = MedicalFeatureEngineer()
            
            # 更新全局变量
            global MODELS, SCALERS, FEATURE_NAMES, LABEL_ENCODER, FEATURE_ENGINEER, MODEL_CONFIG
            MODELS = self.models
            SCALERS = self.scalers
            FEATURE_NAMES = self.feature_names
            LABEL_ENCODER = self.label_encoder
            FEATURE_ENGINEER = self.feature_engineer
            MODEL_CONFIG = self.config
            
            logger.info(f"🎉 模型加载完成，可用模型: {list(self.models.keys())}")
            return True
            
        except Exception as e:
            logger.error(f"❌ 模型加载失败: {e}")
            return False

# 实例化模型管理器
model_manager = ModelManager()

# 特征处理函数
def create_features_from_vital_signs(data: Union[VitalSigns, ExtendedHealthData]) -> np.ndarray:
    """从生理指标创建特征向量"""
    try:
        # 转换为DataFrame
        data_dict = data.dict()
        df = pd.DataFrame([data_dict])
        
        # 使用特征工程器创建衍生特征
        if FEATURE_ENGINEER:
            df_features = FEATURE_ENGINEER.create_derived_features(df)
        else:
            df_features = df
        
        # 确保特征顺序与训练时一致
        if FEATURE_NAMES:
            # 只保留训练时使用的特征
            available_features = [col for col in FEATURE_NAMES if col in df_features.columns]
            missing_features = [col for col in FEATURE_NAMES if col not in df_features.columns]
            
            if missing_features:
                logger.warning(f"⚠️ 缺失特征: {missing_features}")
                # 用0填充缺失特征
                for feature in missing_features:
                    df_features[feature] = 0
            
            features = df_features[FEATURE_NAMES].values
        else:
            # 使用所有数值特征
            numeric_cols = df_features.select_dtypes(include=[np.number]).columns
            features = df_features[numeric_cols].values
        
        # 特征缩放
        if 'default' in SCALERS:
            features = SCALERS['default'].transform(features)
        
        return features[0]  # 返回单个样本的特征
        
    except Exception as e:
        logger.error(f"❌ 特征创建失败: {e}")
        raise HTTPException(status_code=500, detail=f"特征处理错误: {str(e)}")

def generate_health_recommendations(data: ExtendedHealthData, risk_level: str, 
                                  detailed_metrics: Dict[str, float]) -> List[str]:
    """生成个性化健康建议"""
    recommendations = []
    
    # 基础建议
    if risk_level == "低风险":
        recommendations.extend([
            "保持当前健康状态",
            "定期进行体检监测",
            "坚持均衡饮食和适量运动"
        ])
    elif risk_level == "中风险":
        recommendations.extend([
            "建议咨询医生进行详细检查",
            "注意监测关键生理指标变化",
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
        recommendations.append("血压偏高，建议控制饮食盐分摄入，增加有氧运动")
    
    if data.heart_rate > 100:
        recommendations.append("心率偏快，避免过度兴奋和剧烈运动，注意休息")
    elif data.heart_rate < 60:
        recommendations.append("心率偏慢，如有胸闷气短症状请及时就医")
    
    if hasattr(data, 'weight') and hasattr(data, 'height') and data.weight and data.height:
        bmi = data.weight / (data.height / 100) ** 2
        if bmi > 25:
            recommendations.append("体重超标，建议控制饮食并增加运动量")
        elif bmi < 18.5:
            recommendations.append("体重偏轻，建议加强营养摄入")
    
    if data.oxygen_saturation < 95:
        recommendations.append("血氧饱和度偏低，注意呼吸状况，必要时吸氧")
    
    if hasattr(data, 'glucose') and data.glucose:
        if data.glucose > 126:
            recommendations.append("血糖偏高，建议控制糖分摄入，监测血糖变化")
        elif data.glucose < 70:
            recommendations.append("血糖偏低，注意及时补充糖分")
    
    return recommendations

# API路由定义
@app.on_event("startup")
async def startup_event():
    """应用启动时加载模型"""
    logger.info("🚀 健康助手API服务启动中...")
    
    # 加载模型
    success = model_manager.load_models()
    if not success:
        logger.error("❌ 模型加载失败，服务可能无法正常工作")
    else:
        logger.info("✅ 健康助手API服务启动成功")

@app.get("/", response_model=Dict[str, str])
async def root():
    """根路径，返回API信息"""
    return {
        "message": "健康助手AI API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs"
    }

@app.get("/health", response_model=Dict[str, Any])
async def health_check():
    """健康检查接口"""
    model_status = len(MODELS) > 0
    
    return {
        "status": "healthy" if model_status else "degraded",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": list(MODELS.keys()),
        "feature_count": len(FEATURE_NAMES),
        "scalers_loaded": list(SCALERS.keys())
    }

@app.get("/models/info", response_model=List[ModelInfo])
async def get_models_info():
    """获取模型信息"""
    models_info = []
    
    for model_name, model in MODELS.items():
        model_info = ModelInfo(
            model_name=model_name,
            task_type=MODEL_CONFIG.get('task_type', 'unknown'),
            feature_count=len(FEATURE_NAMES),
            model_version="1.0.0",
            last_updated=datetime.now().isoformat()
        )
        models_info.append(model_info)
    
    return models_info

@app.post("/predict/health-risk", response_model=HealthPrediction)
async def predict_health_risk(data: ExtendedHealthData):
    """预测健康风险"""
    try:
        logger.info(f"📊 收到健康风险预测请求: {data.dict()}")
        
        if not MODELS:
            raise HTTPException(status_code=503, detail="模型未加载")
        
        # 创建特征
        features = create_features_from_vital_signs(data)
        
        # 获取最佳模型
        model = MODELS.get('best')
        if model is None:
            raise HTTPException(status_code=503, detail="最佳模型未找到")
        
        # 模型预测
        if hasattr(model, 'predict_proba'):
            # Scikit-learn模型
            prediction = model.predict([features])[0]
            probabilities = model.predict_proba([features])[0]
            confidence = float(np.max(probabilities))
        elif isinstance(model, nn.Module):
            # PyTorch模型
            model.eval()
            with torch.no_grad():
                features_tensor = torch.FloatTensor([features])
                outputs = model(features_tensor)
                
                if MODEL_CONFIG.get('task_type') == 'classification':
                    probabilities = torch.softmax(outputs, dim=1)[0].numpy()
                    prediction = int(torch.argmax(outputs, dim=1)[0])
                    confidence = float(np.max(probabilities))
                else:
                    prediction = float(outputs[0][0])
                    confidence = 0.8  # 回归任务的置信度估计
        else:
            # 其他模型
            prediction = model.predict([features])[0]
            confidence = 0.8
        
        # 处理预测结果
        if MODEL_CONFIG.get('task_type') == 'classification':
            # 分类任务：风险等级
            if LABEL_ENCODER:
                risk_level = LABEL_ENCODER.inverse_transform([prediction])[0]
            else:
                risk_levels = ["低风险", "中风险", "高风险"]
                risk_level = risk_levels[prediction] if prediction < len(risk_levels) else "未知"
            
            risk_score = confidence
        else:
            # 回归任务：风险评分
            risk_score = float(prediction)
            if risk_score < 2:
                risk_level = "低风险"
            elif risk_score < 5:
                risk_level = "中风险"
            else:
                risk_level = "高风险"
            confidence = 0.8
        
        # 计算详细指标
        detailed_metrics = {
            "bmi": data.weight / (data.height / 100) ** 2 if data.weight and data.height else 0,
            "mean_arterial_pressure": (data.systolic_bp + 2 * data.diastolic_bp) / 3,
            "pulse_pressure": data.systolic_bp - data.diastolic_bp,
            "heart_rate_zone": "normal" if 60 <= data.heart_rate <= 100 else "abnormal"
        }
        
        # 生成建议
        recommendations = generate_health_recommendations(data, risk_level, detailed_metrics)
        
        result = HealthPrediction(
            risk_level=risk_level,
            risk_score=risk_score,
            confidence=confidence,
            recommendations=recommendations,
            detailed_metrics=detailed_metrics
        )
        
        logger.info(f"✅ 预测完成: {risk_level}, 评分: {risk_score:.3f}")
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ 预测失败: {e}")
        raise HTTPException(status_code=500, detail=f"预测错误: {str(e)}")

@app.post("/predict/basic", response_model=HealthPrediction)
async def predict_basic_health(data: VitalSigns):
    """基础生理指标健康预测"""
    # 转换为扩展数据格式，使用默认值
    extended_data = ExtendedHealthData(
        **data.dict(),
        age=35,  # 默认年龄
        weight=70,  # 默认体重
        height=170,  # 默认身高
        gender=None
    )
    
    return await predict_health_risk(extended_data)

@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """批量健康预测"""
    try:
        logger.info(f"📊 收到批量预测请求，数量: {len(request.data)}")
        
        predictions = []
        errors = []
        failed_count = 0
        
        for i, data in enumerate(request.data):
            try:
                prediction = await predict_health_risk(data)
                predictions.append(prediction)
            except Exception as e:
                error_msg = f"样本 {i+1} 预测失败: {str(e)}"
                errors.append(error_msg)
                failed_count += 1
                logger.warning(error_msg)
        
        response = BatchPredictionResponse(
            predictions=predictions,
            processed_count=len(predictions),
            failed_count=failed_count,
            errors=errors
        )
        
        logger.info(f"✅ 批量预测完成: 成功 {len(predictions)}, 失败 {failed_count}")
        
        return response
        
    except Exception as e:
        logger.error(f"❌ 批量预测失败: {e}")
        raise HTTPException(status_code=500, detail=f"批量预测错误: {str(e)}")

@app.get("/features/importance", response_model=Dict[str, Any])
async def get_feature_importance():
    """获取特征重要性"""
    try:
        model = MODELS.get('best')
        if model is None:
            raise HTTPException(status_code=503, detail="模型未加载")
        
        importance_data = {}
        
        if hasattr(model, 'feature_importances_'):
            # 树模型的特征重要性
            importance = model.feature_importances_
            importance_dict = dict(zip(FEATURE_NAMES[:len(importance)], importance))
            
            # 排序
            sorted_importance = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
            
            importance_data = {
                "type": "feature_importance",
                "features": [{"name": name, "importance": float(imp)} for name, imp in sorted_importance[:20]]
            }
        elif hasattr(model, 'coef_'):
            # 线性模型的系数
            coef = np.abs(model.coef_).flatten()
            coef_dict = dict(zip(FEATURE_NAMES[:len(coef)], coef))
            
            sorted_coef = sorted(coef_dict.items(), key=lambda x: x[1], reverse=True)
            
            importance_data = {
                "type": "coefficient",
                "features": [{"name": name, "coefficient": float(coef)} for name, coef in sorted_coef[:20]]
            }
        else:
            importance_data = {
                "type": "not_available",
                "message": "当前模型不支持特征重要性分析"
            }
        
        return importance_data
        
    except Exception as e:
        logger.error(f"❌ 获取特征重要性失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取特征重要性错误: {str(e)}")

@app.get("/stats/usage", response_model=Dict[str, Any])
async def get_usage_stats():
    """获取API使用统计"""
    # 这里可以实现真实的统计逻辑，比如从数据库读取
    return {
        "total_predictions": 1000,  # 示例数据
        "today_predictions": 50,
        "average_response_time": "150ms",
        "uptime": "99.9%",
        "last_updated": datetime.now().isoformat()
    }

# 错误处理
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """HTTP异常处理"""
    logger.error(f"HTTP错误: {exc.status_code} - {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail, "timestamp": datetime.now().isoformat()}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """通用异常处理"""
    logger.error(f"未预期错误: {exc}")
    return JSONResponse(
        status_code=500,
        content={"error": "内部服务器错误", "timestamp": datetime.now().isoformat()}
    )

# 启动配置
def create_app() -> FastAPI:
    """创建并配置FastAPI应用"""
    return app

# 命令行启动
def main():
    """主函数 - 启动API服务器"""
    import argparse
    
    parser = argparse.ArgumentParser(description="健康助手API服务器")
    parser.add_argument("--host", default="0.0.0.0", help="服务器地址")
    parser.add_argument("--port", type=int, default=8000, help="服务器端口")
    parser.add_argument("--models-dir", default="./models", help="模型目录")
    parser.add_argument("--reload", action="store_true", help="开发模式（自动重载）")
    
    args = parser.parse_args()
    
    # 设置模型目录
    global model_manager
    model_manager = ModelManager(args.models_dir)
    
    logger.info(f"🚀 启动健康助手API服务器...")
    logger.info(f"📡 地址: http://{args.host}:{args.port}")
    logger.info(f"📚 文档: http://{args.host}:{args.port}/docs")
    logger.info(f"📁 模型目录: {args.models_dir}")
    
    # 启动服务器
    uvicorn.run(
        "api_server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info"
    )

if __name__ == "__main__":
    main()