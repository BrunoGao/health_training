#!/usr/bin/env python3
"""
健康风险预测API服务 - Apple M2 Ultra优化版
提供高性能的健康风险评估API接口
"""

import sys
import time
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Union
import logging
from datetime import datetime
import asyncio
import uvicorn
from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
import json

# 添加src目录
sys.path.append(str(Path(__file__).parent / "src"))

# 导入M2优化模块
try:
    from m2_ultra_optimizer import setup_m2_ultra_optimization
except ImportError:
    print("⚠️ M2优化模块不可用，使用标准配置")
    setup_m2_ultra_optimization = lambda: None

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('health_api.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 初始化M2优化
optimizer = setup_m2_ultra_optimization()

# FastAPI应用
app = FastAPI(
    title="健康风险预测API",
    description="Apple M2 Ultra优化的健康风险评估系统",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局模型缓存
class ModelCache:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.config = None
        self.load_time = None
        self.prediction_count = 0
        
    def load_models(self):
        """加载训练好的模型"""
        try:
            models_dir = Path("./models")
            
            logger.info("🔄 加载M2 Ultra训练的模型...")
            start_time = time.time()
            
            # 加载模型组件
            self.model = joblib.load(models_dir / "best_model.pkl")
            self.feature_names = joblib.load(models_dir / "feature_names.pkl")
            self.config = joblib.load(models_dir / "training_config.pkl")
            
            # 尝试加载scaler（如果存在）
            try:
                self.scaler = joblib.load(models_dir / "feature_scaler.pkl")
            except:
                self.scaler = None
                
            self.load_time = time.time() - start_time
            
            logger.info(f"✅ 模型加载完成，耗时: {self.load_time:.2f}秒")
            logger.info(f"🤖 模型类型: {type(self.model).__name__}")
            logger.info(f"📊 特征数量: {len(self.feature_names)}")
            logger.info(f"🎯 任务类型: {self.config.get('task_type', 'unknown')}")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ 模型加载失败: {e}")
            return False
    
    def is_loaded(self):
        return self.model is not None

# 全局模型缓存实例
model_cache = ModelCache()

# 数据模型定义
class HealthRecord(BaseModel):
    """单个健康记录"""
    age: int = Field(..., ge=0, le=120, description="年龄")
    billing_amount: float = Field(..., ge=0, description="医疗费用")
    high_cost: Optional[int] = Field(None, ge=0, le=1, description="高费用标记")
    high_risk_condition: Optional[int] = Field(None, ge=0, le=1, description="高风险疾病标记")
    
    @validator('high_cost', pre=True, always=True)
    def set_high_cost(cls, v, values):
        if v is None and 'billing_amount' in values:
            # 自动计算高费用标记（以30000为阈值）
            return 1 if values['billing_amount'] > 30000 else 0
        return v
    
    @validator('high_risk_condition', pre=True, always=True)
    def set_default_risk(cls, v):
        return v if v is not None else 0

class BatchHealthRecords(BaseModel):
    """批量健康记录"""
    records: List[HealthRecord] = Field(..., description="健康记录列表")
    
class PredictionResponse(BaseModel):
    """预测响应"""
    risk_level: int = Field(..., description="风险等级 (0: 低风险, 1: 高风险)")
    risk_probability: float = Field(..., description="高风险概率")
    confidence: float = Field(..., description="预测置信度")
    processing_time_ms: float = Field(..., description="处理时间(毫秒)")
    
class BatchPredictionResponse(BaseModel):
    """批量预测响应"""
    predictions: List[PredictionResponse]
    total_count: int
    avg_processing_time_ms: float
    
class ModelStatus(BaseModel):
    """模型状态"""
    status: str
    model_type: str
    feature_count: int
    prediction_count: int
    load_time: float
    uptime_seconds: float

# 依赖函数
def get_model():
    """获取已加载的模型"""
    if not model_cache.is_loaded():
        if not model_cache.load_models():
            raise HTTPException(status_code=503, detail="模型未加载或加载失败")
    return model_cache

# API接口
@app.on_event("startup")
async def startup_event():
    """应用启动时加载模型"""
    logger.info("🚀 启动健康风险预测API服务...")
    success = model_cache.load_models()
    if not success:
        logger.error("❌ 模型加载失败，API可能无法正常工作")

@app.get("/", tags=["系统"])
async def root():
    """根路径 - API信息"""
    return {
        "service": "健康风险预测API",
        "version": "2.0.0",
        "optimization": "Apple M2 Ultra",
        "endpoints": {
            "predict": "/predict - 单个预测",
            "batch_predict": "/batch_predict - 批量预测", 
            "status": "/status - 系统状态",
            "health": "/health - 健康检查"
        }
    }

@app.get("/health", tags=["系统"])
async def health_check():
    """健康检查"""
    is_healthy = model_cache.is_loaded()
    return {
        "status": "healthy" if is_healthy else "unhealthy",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": is_healthy
    }

@app.get("/status", response_model=ModelStatus, tags=["系统"])
async def get_status(cache: ModelCache = Depends(get_model)):
    """获取模型状态"""
    uptime = time.time() - (cache.load_time if cache.load_time else 0)
    
    return ModelStatus(
        status="ready",
        model_type=type(cache.model).__name__,
        feature_count=len(cache.feature_names),
        prediction_count=cache.prediction_count,
        load_time=cache.load_time or 0,
        uptime_seconds=uptime
    )

@app.post("/predict", response_model=PredictionResponse, tags=["预测"])
async def predict_health_risk(
    record: HealthRecord,
    cache: ModelCache = Depends(get_model)
):
    """单个健康风险预测"""
    try:
        start_time = time.time()
        
        # 准备输入数据
        input_data = pd.DataFrame([{
            'Age': record.age,
            'Billing Amount': record.billing_amount,
            'high_cost': record.high_cost,
            'high_risk_condition': record.high_risk_condition
        }])
        
        # 确保列顺序与训练时一致
        input_data = input_data[cache.feature_names]
        
        # 预测
        prediction = cache.model.predict(input_data)[0]
        prediction_proba = cache.model.predict_proba(input_data)[0]
        
        # 计算置信度（使用最高概率作为置信度）
        confidence = max(prediction_proba)
        high_risk_prob = prediction_proba[1] if len(prediction_proba) > 1 else prediction_proba[0]
        
        processing_time = (time.time() - start_time) * 1000
        
        # 更新计数器
        cache.prediction_count += 1
        
        logger.info(f"🔮 预测完成: 风险等级={prediction}, 概率={high_risk_prob:.3f}, 耗时={processing_time:.1f}ms")
        
        return PredictionResponse(
            risk_level=int(prediction),
            risk_probability=float(high_risk_prob),
            confidence=float(confidence),
            processing_time_ms=processing_time
        )
        
    except Exception as e:
        logger.error(f"❌ 预测失败: {e}")
        raise HTTPException(status_code=500, detail=f"预测失败: {str(e)}")

@app.post("/batch_predict", response_model=BatchPredictionResponse, tags=["预测"])
async def batch_predict_health_risk(
    batch: BatchHealthRecords,
    background_tasks: BackgroundTasks,
    cache: ModelCache = Depends(get_model)
):
    """批量健康风险预测"""
    try:
        start_time = time.time()
        
        if len(batch.records) > 1000:
            raise HTTPException(status_code=400, detail="批量预测最多支持1000条记录")
        
        # 准备批量输入数据
        input_data = pd.DataFrame([
            {
                'Age': record.age,
                'Billing Amount': record.billing_amount,
                'high_cost': record.high_cost,
                'high_risk_condition': record.high_risk_condition
            }
            for record in batch.records
        ])
        
        # 确保列顺序
        input_data = input_data[cache.feature_names]
        
        # 批量预测
        predictions = cache.model.predict(input_data)
        predictions_proba = cache.model.predict_proba(input_data)
        
        # 构建响应
        results = []
        for i, (pred, proba) in enumerate(zip(predictions, predictions_proba)):
            confidence = max(proba)
            high_risk_prob = proba[1] if len(proba) > 1 else proba[0]
            
            results.append(PredictionResponse(
                risk_level=int(pred),
                risk_probability=float(high_risk_prob),
                confidence=float(confidence),
                processing_time_ms=0  # 批量处理时单个时间为0
            ))
        
        total_time = (time.time() - start_time) * 1000
        avg_time = total_time / len(batch.records)
        
        # 更新计数器
        cache.prediction_count += len(batch.records)
        
        logger.info(f"🔮 批量预测完成: {len(batch.records)}条记录, 总耗时={total_time:.1f}ms, 平均={avg_time:.1f}ms/条")
        
        return BatchPredictionResponse(
            predictions=results,
            total_count=len(results),
            avg_processing_time_ms=avg_time
        )
        
    except Exception as e:
        logger.error(f"❌ 批量预测失败: {e}")
        raise HTTPException(status_code=500, detail=f"批量预测失败: {str(e)}")

@app.get("/model/info", tags=["模型"])
async def get_model_info(cache: ModelCache = Depends(get_model)):
    """获取模型详细信息"""
    return {
        "model_type": type(cache.model).__name__,
        "feature_names": cache.feature_names,
        "training_config": cache.config,
        "feature_count": len(cache.feature_names),
        "prediction_count": cache.prediction_count,
        "load_time": cache.load_time,
        "has_scaler": cache.scaler is not None
    }

# 性能监控接口
@app.get("/metrics", tags=["监控"])
async def get_metrics(cache: ModelCache = Depends(get_model)):
    """获取性能指标"""
    uptime = time.time() - (cache.load_time if cache.load_time else 0)
    
    return {
        "uptime_seconds": uptime,
        "total_predictions": cache.prediction_count,
        "predictions_per_second": cache.prediction_count / max(uptime, 1),
        "memory_usage": "N/A",  # 可以集成psutil获取内存使用
        "model_status": "loaded" if cache.is_loaded() else "not_loaded"
    }

if __name__ == "__main__":
    # 配置uvicorn服务器，利用M2 Ultra多核性能
    logger.info("🍎 启动Apple M2 Ultra优化的健康风险预测API服务...")
    
    uvicorn.run(
        "health_model_api:app",
        host="0.0.0.0",
        port=8085,
        workers=4,  # 利用M2 Ultra多核
        log_level="info",
        access_log=True,
        reload=False
    )