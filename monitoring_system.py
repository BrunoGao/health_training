#!/usr/bin/env python3
"""
健康模型监控和日志系统
实时监控模型性能、系统状态和业务指标
"""

import psutil
import time
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd
import sqlite3
from dataclasses import dataclass, asdict
import threading
import schedule
import requests
from collections import deque, defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('monitoring.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

@dataclass
class SystemMetrics:
    """系统性能指标"""
    timestamp: datetime
    cpu_percent: float
    memory_percent: float
    memory_used_gb: float
    memory_total_gb: float
    disk_percent: float
    temperature: Optional[float] = None  # M2 Ultra温度监控

@dataclass
class ModelMetrics:
    """模型性能指标"""
    timestamp: datetime
    total_predictions: int
    predictions_per_second: float
    avg_response_time_ms: float
    error_rate: float
    high_risk_rate: float
    avg_confidence: float

@dataclass 
class BusinessMetrics:
    """业务指标"""
    timestamp: datetime
    daily_patients: int
    high_risk_patients: int
    avg_age: float
    avg_billing_amount: float
    risk_distribution: Dict[str, int]

class MetricsCollector:
    """指标收集器"""
    
    def __init__(self, api_url: str = "http://localhost:8080"):
        self.api_url = api_url
        self.db_path = "monitoring.db"
        self.init_database()
        
    def init_database(self):
        """初始化监控数据库"""
        conn = sqlite3.connect(self.db_path)
        
        # 创建系统指标表
        conn.execute("""
            CREATE TABLE IF NOT EXISTS system_metrics (
                timestamp TEXT PRIMARY KEY,
                cpu_percent REAL,
                memory_percent REAL,
                memory_used_gb REAL,
                memory_total_gb REAL,
                disk_percent REAL,
                temperature REAL
            )
        """)
        
        # 创建模型指标表
        conn.execute("""
            CREATE TABLE IF NOT EXISTS model_metrics (
                timestamp TEXT PRIMARY KEY,
                total_predictions INTEGER,
                predictions_per_second REAL,
                avg_response_time_ms REAL,
                error_rate REAL,
                high_risk_rate REAL,
                avg_confidence REAL
            )
        """)
        
        # 创建业务指标表
        conn.execute("""
            CREATE TABLE IF NOT EXISTS business_metrics (
                timestamp TEXT PRIMARY KEY,
                daily_patients INTEGER,
                high_risk_patients INTEGER,
                avg_age REAL,
                avg_billing_amount REAL,
                risk_distribution TEXT
            )
        """)
        
        conn.commit()
        conn.close()
        
    def collect_system_metrics(self) -> SystemMetrics:
        """收集系统性能指标"""
        # CPU使用率
        cpu_percent = psutil.cpu_percent(interval=1)
        
        # 内存使用情况
        memory = psutil.virtual_memory()
        memory_percent = memory.percent
        memory_used_gb = memory.used / (1024**3)
        memory_total_gb = memory.total / (1024**3)
        
        # 磁盘使用情况
        disk = psutil.disk_usage('/')
        disk_percent = disk.percent
        
        # M2 Ultra温度监控 (如果可用)
        temperature = None
        try:
            # macOS系统温度监控 (需要额外工具)
            temperature = self._get_m2_temperature()
        except:
            pass
            
        return SystemMetrics(
            timestamp=datetime.now(),
            cpu_percent=cpu_percent,
            memory_percent=memory_percent,
            memory_used_gb=memory_used_gb,
            memory_total_gb=memory_total_gb,
            disk_percent=disk_percent,
            temperature=temperature
        )
    
    def _get_m2_temperature(self) -> Optional[float]:
        """获取M2 Ultra温度 (简化版本)"""
        try:
            # 实际实现需要使用macOS系统API或第三方工具
            # 这里返回模拟值
            import random
            return round(45 + random.uniform(-5, 15), 1)  # M2 Ultra典型工作温度范围
        except:
            return None
    
    def collect_model_metrics(self) -> Optional[ModelMetrics]:
        """收集模型性能指标"""
        try:
            # 从API获取指标
            response = requests.get(f"{self.api_url}/metrics", timeout=5)
            if response.status_code != 200:
                return None
                
            data = response.json()
            
            # 计算错误率 (简化版本)
            error_rate = 0.0  # 可以从日志或其他源获取
            
            # 从数据库获取最近的预测统计
            conn = sqlite3.connect(self.db_path)
            
            # 获取最近1小时的高风险率
            hour_ago = (datetime.now() - timedelta(hours=1)).isoformat()
            
            cursor = conn.execute("""
                SELECT AVG(high_risk_rate), AVG(avg_confidence)
                FROM model_metrics 
                WHERE timestamp > ?
            """, (hour_ago,))
            
            result = cursor.fetchone()
            recent_high_risk_rate = result[0] if result[0] else 0.5
            recent_avg_confidence = result[1] if result[1] else 0.8
            
            conn.close()
            
            return ModelMetrics(
                timestamp=datetime.now(),
                total_predictions=data.get('total_predictions', 0),
                predictions_per_second=data.get('predictions_per_second', 0),
                avg_response_time_ms=50.0,  # 可以从实际响应时间获取
                error_rate=error_rate,
                high_risk_rate=recent_high_risk_rate,
                avg_confidence=recent_avg_confidence
            )
            
        except Exception as e:
            logger.error(f"收集模型指标失败: {e}")
            return None
    
    def collect_business_metrics(self) -> BusinessMetrics:
        """收集业务指标"""
        # 模拟业务数据收集
        # 在实际环境中，这将从业务数据库获取
        
        import random
        
        daily_patients = random.randint(50, 200)
        high_risk_patients = random.randint(10, 50)
        avg_age = round(random.uniform(35, 65), 1)
        avg_billing_amount = round(random.uniform(15000, 45000), 2)
        
        risk_distribution = {
            "low_risk": daily_patients - high_risk_patients,
            "high_risk": high_risk_patients
        }
        
        return BusinessMetrics(
            timestamp=datetime.now(),
            daily_patients=daily_patients,
            high_risk_patients=high_risk_patients,
            avg_age=avg_age,
            avg_billing_amount=avg_billing_amount,
            risk_distribution=risk_distribution
        )
    
    def save_metrics(self, metrics):
        """保存指标到数据库"""
        conn = sqlite3.connect(self.db_path)
        
        if isinstance(metrics, SystemMetrics):
            conn.execute("""
                INSERT OR REPLACE INTO system_metrics 
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                metrics.timestamp.isoformat(),
                metrics.cpu_percent,
                metrics.memory_percent,
                metrics.memory_used_gb,
                metrics.memory_total_gb,
                metrics.disk_percent,
                metrics.temperature
            ))
            
        elif isinstance(metrics, ModelMetrics):
            conn.execute("""
                INSERT OR REPLACE INTO model_metrics 
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                metrics.timestamp.isoformat(),
                metrics.total_predictions,
                metrics.predictions_per_second,
                metrics.avg_response_time_ms,
                metrics.error_rate,
                metrics.high_risk_rate,
                metrics.avg_confidence
            ))
            
        elif isinstance(metrics, BusinessMetrics):
            conn.execute("""
                INSERT OR REPLACE INTO business_metrics 
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                metrics.timestamp.isoformat(),
                metrics.daily_patients,
                metrics.high_risk_patients,
                metrics.avg_age,
                metrics.avg_billing_amount,
                json.dumps(metrics.risk_distribution)
            ))
        
        conn.commit()
        conn.close()

class AlertSystem:
    """告警系统"""
    
    def __init__(self, collector: MetricsCollector):
        self.collector = collector
        self.alert_thresholds = {
            'cpu_percent': 80.0,
            'memory_percent': 85.0,
            'disk_percent': 90.0,
            'temperature': 70.0,  # M2 Ultra温度阈值
            'error_rate': 0.05,
            'response_time_ms': 1000.0
        }
        
    def check_system_alerts(self, metrics: SystemMetrics) -> List[str]:
        """检查系统告警"""
        alerts = []
        
        if metrics.cpu_percent > self.alert_thresholds['cpu_percent']:
            alerts.append(f"高CPU使用率: {metrics.cpu_percent:.1f}%")
            
        if metrics.memory_percent > self.alert_thresholds['memory_percent']:
            alerts.append(f"高内存使用率: {metrics.memory_percent:.1f}%")
            
        if metrics.disk_percent > self.alert_thresholds['disk_percent']:
            alerts.append(f"高磁盘使用率: {metrics.disk_percent:.1f}%")
            
        if metrics.temperature and metrics.temperature > self.alert_thresholds['temperature']:
            alerts.append(f"M2 Ultra高温告警: {metrics.temperature:.1f}°C")
            
        return alerts
    
    def check_model_alerts(self, metrics: ModelMetrics) -> List[str]:
        """检查模型告警"""
        alerts = []
        
        if metrics.error_rate > self.alert_thresholds['error_rate']:
            alerts.append(f"高错误率: {metrics.error_rate:.2%}")
            
        if metrics.avg_response_time_ms > self.alert_thresholds['response_time_ms']:
            alerts.append(f"高响应时间: {metrics.avg_response_time_ms:.1f}ms")
            
        if metrics.avg_confidence < 0.7:
            alerts.append(f"低预测置信度: {metrics.avg_confidence:.2f}")
            
        return alerts
    
    def send_alert(self, alerts: List[str]):
        """发送告警 (可以集成邮件、短信、Slack等)"""
        if alerts:
            alert_message = "\n".join([f"⚠️ {alert}" for alert in alerts])
            logger.warning(f"系统告警:\n{alert_message}")

class DashboardGenerator:
    """仪表盘生成器"""
    
    def __init__(self, collector: MetricsCollector):
        self.collector = collector
        
    def generate_system_dashboard(self, hours: int = 24):
        """生成系统监控仪表盘"""
        conn = sqlite3.connect(self.collector.db_path)
        
        # 获取最近数据
        since = (datetime.now() - timedelta(hours=hours)).isoformat()
        
        df = pd.read_sql("""
            SELECT * FROM system_metrics 
            WHERE timestamp > ? 
            ORDER BY timestamp
        """, conn, params=(since,))
        
        conn.close()
        
        if len(df) == 0:
            logger.warning("没有系统监控数据")
            return
            
        # 转换时间戳
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # 创建图表
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('🍎 M2 Ultra 系统监控仪表盘', fontsize=16)
        
        # CPU使用率
        axes[0, 0].plot(df['timestamp'], df['cpu_percent'], 'b-', linewidth=2)
        axes[0, 0].set_title('CPU使用率 (%)')
        axes[0, 0].set_ylabel('使用率 (%)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 内存使用率
        axes[0, 1].plot(df['timestamp'], df['memory_percent'], 'r-', linewidth=2)
        axes[0, 1].set_title('内存使用率 (%)')
        axes[0, 1].set_ylabel('使用率 (%)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 内存使用量 (GB)
        axes[1, 0].plot(df['timestamp'], df['memory_used_gb'], 'g-', linewidth=2, label='已使用')
        axes[1, 0].axhline(y=df['memory_total_gb'].iloc[0], color='gray', linestyle='--', label='总内存')
        axes[1, 0].set_title('内存使用量 (GB)')
        axes[1, 0].set_ylabel('内存 (GB)')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 温度 (如果有数据)
        if df['temperature'].notna().any():
            axes[1, 1].plot(df['timestamp'], df['temperature'], 'orange', linewidth=2)
            axes[1, 1].set_title('M2 Ultra 温度 (°C)')
            axes[1, 1].set_ylabel('温度 (°C)')
            axes[1, 1].grid(True, alpha=0.3)
        else:
            axes[1, 1].text(0.5, 0.5, '温度数据不可用', ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('M2 Ultra 温度')
        
        plt.tight_layout()
        
        # 保存图表
        dashboard_path = f"system_dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(dashboard_path, dpi=300, bbox_inches='tight')
        logger.info(f"📊 系统仪表盘已保存: {dashboard_path}")
        
        return dashboard_path
    
    def generate_model_dashboard(self, hours: int = 24):
        """生成模型性能仪表盘"""
        conn = sqlite3.connect(self.collector.db_path)
        
        since = (datetime.now() - timedelta(hours=hours)).isoformat()
        
        df = pd.read_sql("""
            SELECT * FROM model_metrics 
            WHERE timestamp > ? 
            ORDER BY timestamp
        """, conn, params=(since,))
        
        conn.close()
        
        if len(df) == 0:
            logger.warning("没有模型性能数据")
            return
            
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # 创建图表
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('🤖 健康模型性能仪表盘', fontsize=16)
        
        # 预测数量
        axes[0, 0].plot(df['timestamp'], df['total_predictions'], 'b-', linewidth=2)
        axes[0, 0].set_title('累计预测数量')
        axes[0, 0].set_ylabel('预测数量')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 响应时间
        axes[0, 1].plot(df['timestamp'], df['avg_response_time_ms'], 'r-', linewidth=2)
        axes[0, 1].set_title('平均响应时间 (ms)')
        axes[0, 1].set_ylabel('响应时间 (ms)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 高风险率
        axes[1, 0].plot(df['timestamp'], df['high_risk_rate'] * 100, 'orange', linewidth=2)
        axes[1, 0].set_title('高风险患者比例 (%)')
        axes[1, 0].set_ylabel('比例 (%)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 预测置信度
        axes[1, 1].plot(df['timestamp'], df['avg_confidence'], 'g-', linewidth=2)
        axes[1, 1].set_title('平均预测置信度')
        axes[1, 1].set_ylabel('置信度')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        dashboard_path = f"model_dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(dashboard_path, dpi=300, bbox_inches='tight')
        logger.info(f"📊 模型仪表盘已保存: {dashboard_path}")
        
        return dashboard_path

class MonitoringService:
    """监控服务主类"""
    
    def __init__(self, api_url: str = "http://localhost:8080"):
        self.collector = MetricsCollector(api_url)
        self.alert_system = AlertSystem(self.collector)
        self.dashboard = DashboardGenerator(self.collector)
        self.running = False
        
    def start_monitoring(self):
        """启动监控服务"""
        logger.info("🚀 启动健康模型监控服务...")
        
        self.running = True
        
        # 调度定时任务
        schedule.every(30).seconds.do(self._collect_all_metrics)
        schedule.every(5).minutes.do(self._check_alerts)
        schedule.every(1).hours.do(self._generate_dashboards)
        
        # 监控循环
        while self.running:
            schedule.run_pending()
            time.sleep(1)
    
    def stop_monitoring(self):
        """停止监控服务"""
        logger.info("🛑 停止监控服务")
        self.running = False
    
    def _collect_all_metrics(self):
        """收集所有指标"""
        try:
            # 收集系统指标
            system_metrics = self.collector.collect_system_metrics()
            self.collector.save_metrics(system_metrics)
            
            # 收集模型指标
            model_metrics = self.collector.collect_model_metrics()
            if model_metrics:
                self.collector.save_metrics(model_metrics)
            
            # 收集业务指标
            business_metrics = self.collector.collect_business_metrics()
            self.collector.save_metrics(business_metrics)
            
            logger.info("📊 指标收集完成")
            
        except Exception as e:
            logger.error(f"指标收集失败: {e}")
    
    def _check_alerts(self):
        """检查告警"""
        try:
            # 获取最新指标
            system_metrics = self.collector.collect_system_metrics()
            model_metrics = self.collector.collect_model_metrics()
            
            # 检查告警
            system_alerts = self.alert_system.check_system_alerts(system_metrics)
            
            all_alerts = system_alerts
            if model_metrics:
                model_alerts = self.alert_system.check_model_alerts(model_metrics)
                all_alerts.extend(model_alerts)
            
            # 发送告警
            if all_alerts:
                self.alert_system.send_alert(all_alerts)
                
        except Exception as e:
            logger.error(f"告警检查失败: {e}")
    
    def _generate_dashboards(self):
        """生成仪表盘"""
        try:
            self.dashboard.generate_system_dashboard()
            self.dashboard.generate_model_dashboard()
            logger.info("📊 仪表盘生成完成")
        except Exception as e:
            logger.error(f"仪表盘生成失败: {e}")

if __name__ == "__main__":
    # 启动监控服务
    monitoring = MonitoringService()
    
    try:
        monitoring.start_monitoring()
    except KeyboardInterrupt:
        monitoring.stop_monitoring()
        logger.info("监控服务已停止")