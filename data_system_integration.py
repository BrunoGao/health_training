#!/usr/bin/env python3
"""
数据分析系统集成组件
支持多种数据源和分析平台的集成
"""

import pandas as pd
import numpy as np
import requests
import json
import sqlite3
import pymongo
from pathlib import Path
import logging
from typing import Dict, List, Optional, Union, Any
from datetime import datetime, timedelta
import asyncio
import aiohttp
import sqlalchemy
from sqlalchemy import create_engine, text
import time

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HealthModelIntegrator:
    """健康模型数据分析系统集成器"""
    
    def __init__(self, api_url: str = "http://localhost:8080"):
        self.api_url = api_url
        self.session = requests.Session()
        self.batch_size = 1000
        
    def test_connection(self) -> bool:
        """测试API连接"""
        try:
            response = self.session.get(f"{self.api_url}/health", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def predict_single(self, age: int, billing_amount: float, 
                      high_cost: int = None, high_risk_condition: int = None) -> Dict:
        """单个预测"""
        data = {
            "age": age,
            "billing_amount": billing_amount,
            "high_cost": high_cost,
            "high_risk_condition": high_risk_condition
        }
        
        response = self.session.post(f"{self.api_url}/predict", json=data)
        response.raise_for_status()
        return response.json()
    
    def predict_batch(self, records: List[Dict]) -> List[Dict]:
        """批量预测"""
        # 分批处理大量数据
        all_results = []
        
        for i in range(0, len(records), self.batch_size):
            batch = records[i:i + self.batch_size]
            batch_data = {"records": batch}
            
            response = self.session.post(f"{self.api_url}/batch_predict", json=batch_data)
            response.raise_for_status()
            
            result = response.json()
            all_results.extend(result["predictions"])
            
            logger.info(f"处理批次 {i//self.batch_size + 1}, 完成 {len(all_results)}/{len(records)} 条记录")
        
        return all_results
    
    def predict_dataframe(self, df: pd.DataFrame, 
                         age_col: str = 'age', 
                         billing_col: str = 'billing_amount') -> pd.DataFrame:
        """对DataFrame进行批量预测"""
        
        # 准备数据
        records = []
        for _, row in df.iterrows():
            record = {
                "age": int(row[age_col]),
                "billing_amount": float(row[billing_col]),
                "high_cost": int(row.get('high_cost', 1 if row[billing_col] > 30000 else 0)),
                "high_risk_condition": int(row.get('high_risk_condition', 0))
            }
            records.append(record)
        
        # 批量预测
        predictions = self.predict_batch(records)
        
        # 将结果添加到DataFrame
        df_result = df.copy()
        df_result['predicted_risk_level'] = [p['risk_level'] for p in predictions]
        df_result['risk_probability'] = [p['risk_probability'] for p in predictions]
        df_result['prediction_confidence'] = [p['confidence'] for p in predictions]
        
        return df_result

class DatabaseConnector:
    """数据库连接器 - 支持多种数据库"""
    
    def __init__(self, db_type: str = "sqlite", **kwargs):
        self.db_type = db_type
        self.connection_params = kwargs
        self.engine = None
        
    def connect_sqlite(self, db_path: str):
        """连接SQLite数据库"""
        self.engine = create_engine(f"sqlite:///{db_path}")
        return self.engine
    
    def connect_mysql(self, host: str, user: str, password: str, database: str, port: int = 3306):
        """连接MySQL数据库"""
        connection_string = f"mysql+pymysql://{user}:{password}@{host}:{port}/{database}"
        self.engine = create_engine(connection_string)
        return self.engine
    
    def connect_postgresql(self, host: str, user: str, password: str, database: str, port: int = 5432):
        """连接PostgreSQL数据库"""
        connection_string = f"postgresql://{user}:{password}@{host}:{port}/{database}"
        self.engine = create_engine(connection_string)
        return self.engine
    
    def read_data(self, query: str) -> pd.DataFrame:
        """从数据库读取数据"""
        if not self.engine:
            raise ValueError("数据库连接未建立")
        return pd.read_sql(query, self.engine)
    
    def write_data(self, df: pd.DataFrame, table_name: str, if_exists: str = "append"):
        """写入数据到数据库"""
        if not self.engine:
            raise ValueError("数据库连接未建立")
        df.to_sql(table_name, self.engine, if_exists=if_exists, index=False)

class DataPipelineManager:
    """数据管道管理器"""
    
    def __init__(self, model_integrator: HealthModelIntegrator, 
                 db_connector: DatabaseConnector):
        self.model_integrator = model_integrator
        self.db_connector = db_connector
        
    def process_new_patients(self, source_table: str, target_table: str):
        """处理新患者数据"""
        logger.info("🏥 开始处理新患者数据...")
        
        # 读取新患者数据
        query = f"""
        SELECT patient_id, age, billing_amount, medical_condition, 
               admission_date, discharge_date
        FROM {source_table}
        WHERE processed = 0 OR processed IS NULL
        """
        
        df = self.db_connector.read_data(query)
        logger.info(f"📊 读取到 {len(df)} 条新患者记录")
        
        if len(df) == 0:
            logger.info("✅ 没有新数据需要处理")
            return
        
        # 数据预处理
        df['high_cost'] = (df['billing_amount'] > 30000).astype(int)
        df['high_risk_condition'] = df['medical_condition'].isin([
            'Cancer', 'Diabetes', 'Hypertension', 'Asthma', 'Obesity'
        ]).astype(int)
        
        # 批量预测
        predictions_df = self.model_integrator.predict_dataframe(df)
        
        # 添加时间戳
        predictions_df['prediction_timestamp'] = datetime.now()
        predictions_df['processed'] = 1
        
        # 保存结果
        self.db_connector.write_data(predictions_df, target_table)
        
        # 更新源表处理状态
        patient_ids = ','.join([str(id) for id in df['patient_id'].tolist()])
        update_query = f"UPDATE {source_table} SET processed = 1 WHERE patient_id IN ({patient_ids})"
        
        with self.db_connector.engine.connect() as conn:
            conn.execute(text(update_query))
            conn.commit()
        
        logger.info(f"✅ 完成 {len(df)} 条患者记录的风险评估")
        
        return predictions_df
    
    def generate_daily_report(self, date: str = None) -> Dict:
        """生成每日风险评估报告"""
        if not date:
            date = datetime.now().strftime('%Y-%m-%d')
        
        logger.info(f"📊 生成 {date} 的风险评估报告...")
        
        query = f"""
        SELECT 
            COUNT(*) as total_patients,
            SUM(CASE WHEN predicted_risk_level = 1 THEN 1 ELSE 0 END) as high_risk_count,
            AVG(risk_probability) as avg_risk_probability,
            AVG(billing_amount) as avg_billing_amount,
            AVG(age) as avg_age
        FROM patient_predictions 
        WHERE DATE(prediction_timestamp) = '{date}'
        """
        
        result = self.db_connector.read_data(query)
        
        if len(result) == 0 or result.iloc[0]['total_patients'] == 0:
            return {"error": "No data found for the specified date"}
        
        row = result.iloc[0]
        
        report = {
            "date": date,
            "total_patients": int(row['total_patients']),
            "high_risk_count": int(row['high_risk_count']),
            "low_risk_count": int(row['total_patients'] - row['high_risk_count']),
            "high_risk_percentage": round((row['high_risk_count'] / row['total_patients']) * 100, 2),
            "avg_risk_probability": round(row['avg_risk_probability'], 3),
            "avg_billing_amount": round(row['avg_billing_amount'], 2),
            "avg_age": round(row['avg_age'], 1)
        }
        
        logger.info(f"✅ 报告生成完成: {report}")
        return report
    
    def monitor_model_performance(self, days: int = 7) -> Dict:
        """监控模型性能"""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        query = f"""
        SELECT 
            DATE(prediction_timestamp) as date,
            COUNT(*) as prediction_count,
            AVG(prediction_confidence) as avg_confidence,
            AVG(risk_probability) as avg_risk_prob
        FROM patient_predictions 
        WHERE prediction_timestamp >= '{start_date.strftime('%Y-%m-%d')}'
        GROUP BY DATE(prediction_timestamp)
        ORDER BY date
        """
        
        df = self.db_connector.read_data(query)
        
        return {
            "monitoring_period": f"{start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}",
            "total_predictions": df['prediction_count'].sum() if len(df) > 0 else 0,
            "avg_confidence": df['avg_confidence'].mean() if len(df) > 0 else 0,
            "daily_stats": df.to_dict('records') if len(df) > 0 else []
        }

class ExcelIntegration:
    """Excel文件集成"""
    
    def __init__(self, model_integrator: HealthModelIntegrator):
        self.model_integrator = model_integrator
    
    def process_excel_file(self, file_path: str, output_path: str = None) -> str:
        """处理Excel文件并添加预测结果"""
        logger.info(f"📊 处理Excel文件: {file_path}")
        
        # 读取Excel文件
        df = pd.read_excel(file_path)
        logger.info(f"📈 读取到 {len(df)} 行数据")
        
        # 确保必要的列存在
        required_cols = ['age', 'billing_amount']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            # 尝试常见的列名映射
            col_mapping = {
                'Age': 'age',
                'Billing Amount': 'billing_amount',
                'Medical Cost': 'billing_amount',
                'Cost': 'billing_amount'
            }
            
            for old_name, new_name in col_mapping.items():
                if old_name in df.columns:
                    df[new_name] = df[old_name]
        
        # 再次检查
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"缺少必要的列: {missing_cols}")
        
        # 进行预测
        predictions_df = self.model_integrator.predict_dataframe(df)
        
        # 添加风险等级描述
        predictions_df['risk_level_description'] = predictions_df['predicted_risk_level'].map({
            0: '低风险',
            1: '高风险'
        })
        
        # 保存结果
        if not output_path:
            output_path = file_path.replace('.xlsx', '_with_predictions.xlsx')
        
        predictions_df.to_excel(output_path, index=False)
        logger.info(f"✅ 预测结果已保存到: {output_path}")
        
        return output_path

# 使用示例
def main():
    """主函数 - 演示集成使用"""
    logger.info("🔗 健康模型数据分析系统集成演示")
    
    # 1. 初始化组件
    model_integrator = HealthModelIntegrator("http://localhost:8080")
    
    # 2. 测试API连接
    if model_integrator.test_connection():
        logger.info("✅ API连接正常")
    else:
        logger.error("❌ API连接失败，请确保API服务正在运行")
        return
    
    # 3. 单个预测示例
    logger.info("\n🔮 单个预测示例:")
    result = model_integrator.predict_single(age=45, billing_amount=35000)
    logger.info(f"预测结果: {result}")
    
    # 4. 批量预测示例
    logger.info("\n📊 批量预测示例:")
    test_records = [
        {"age": 30, "billing_amount": 15000},
        {"age": 65, "billing_amount": 45000},
        {"age": 25, "billing_amount": 8000}
    ]
    
    batch_results = model_integrator.predict_batch(test_records)
    for i, result in enumerate(batch_results):
        logger.info(f"记录 {i+1}: 风险等级={result['risk_level']}, 概率={result['risk_probability']:.3f}")
    
    # 5. DataFrame预测示例
    logger.info("\n📈 DataFrame预测示例:")
    test_df = pd.DataFrame({
        'patient_id': [1, 2, 3, 4, 5],
        'age': [28, 45, 67, 34, 52],
        'billing_amount': [12000, 35000, 48000, 18000, 29000],
        'medical_condition': ['Diabetes', 'Hypertension', 'Cancer', 'Normal', 'Obesity']
    })
    
    predictions_df = model_integrator.predict_dataframe(test_df)
    logger.info(f"预测完成的DataFrame形状: {predictions_df.shape}")
    logger.info(f"高风险患者数量: {predictions_df['predicted_risk_level'].sum()}")

if __name__ == "__main__":
    main()