# 🍎 健康AI模型系统集成指南

## Apple M2 Ultra优化的健康风险预测系统集成方案

---

## 📋 目录

1. [系统架构](#系统架构)
2. [快速开始](#快速开始)
3. [API服务部署](#api服务部署)
4. [数据系统集成](#数据系统集成)
5. [监控和告警](#监控和告警)
6. [性能优化](#性能优化)
7. [故障排除](#故障排除)

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                    数据分析系统集成架构                        │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
│  │   数据源     │    │  API服务     │    │  监控系统    │     │
│  │             │    │             │    │             │     │
│  │ • 数据库     │───▶│ FastAPI     │───▶│ 实时监控     │     │
│  │ • Excel文件  │    │ M2优化      │    │ 告警系统     │     │
│  │ • CSV文件    │    │ 高性能      │    │ 仪表盘      │     │
│  │ • 实时流     │    │             │    │             │     │
│  └─────────────┘    └─────────────┘    └─────────────┘     │
│                                                             │
│              ┌─────────────────────────────┐               │
│              │      M2 Ultra 优化模型       │               │
│              │                             │               │
│              │ • RandomForest (最佳)        │               │
│              │ • XGBoost (Apple Silicon)   │               │
│              │ • 16核并行处理              │               │
│              │ • 192GB统一内存            │               │
│              └─────────────────────────────┘               │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 快速开始

### 环境要求

- **硬件**: Apple M2 Ultra (推荐) 或其他Apple Silicon
- **操作系统**: macOS 12+ 
- **Python**: 3.9+
- **内存**: 8GB+ (推荐16GB+)

### 安装步骤

```bash
# 1. 克隆项目
git clone https://github.com/BrunoGao/health_train.git
cd health_train

# 2. 创建虚拟环境
python3 -m venv venv
source venv/bin/activate

# 3. 安装依赖 (M2优化版)
pip install -r requirements_m2_ultra.txt

# 4. 验证安装
python3 validate_training.py
```

---

## 🌐 API服务部署

### 1. 启动API服务

```bash
# 启动高性能API服务
python3 health_model_api.py

# 或使用uvicorn (生产环境)
uvicorn health_model_api:app --host 0.0.0.0 --port 8080 --workers 4
```

### 2. API接口说明

#### 🔮 单个预测

```bash
curl -X POST "http://localhost:8080/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "age": 45,
       "billing_amount": 35000,
       "high_cost": 1,
       "high_risk_condition": 1
     }'
```

**响应示例:**
```json
{
  "risk_level": 1,
  "risk_probability": 0.987,
  "confidence": 0.987,
  "processing_time_ms": 12.5
}
```

#### 📊 批量预测

```bash
curl -X POST "http://localhost:8080/batch_predict" \
     -H "Content-Type: application/json" \
     -d '{
       "records": [
         {"age": 30, "billing_amount": 15000},
         {"age": 65, "billing_amount": 45000}
       ]
     }'
```

#### 📈 系统状态

```bash
curl "http://localhost:8080/status"
curl "http://localhost:8080/metrics"
curl "http://localhost:8080/health"
```

### 3. API集成示例

#### Python集成

```python
import requests
import pandas as pd

# 初始化API客户端
api_url = "http://localhost:8080"

# 单个预测
def predict_risk(age, billing_amount):
    data = {
        "age": age,
        "billing_amount": billing_amount
    }
    response = requests.post(f"{api_url}/predict", json=data)
    return response.json()

# 批量预测
def batch_predict(df):
    records = df.to_dict('records')
    data = {"records": records}
    response = requests.post(f"{api_url}/batch_predict", json=data)
    return response.json()

# 使用示例
result = predict_risk(age=45, billing_amount=35000)
print(f"风险等级: {result['risk_level']}")
print(f"风险概率: {result['risk_probability']:.3f}")
```

---

## 🗄️ 数据系统集成

### 1. 数据库集成

#### SQLite集成

```python
from data_system_integration import DatabaseConnector, DataPipelineManager, HealthModelIntegrator

# 初始化组件
model_integrator = HealthModelIntegrator("http://localhost:8080")
db_connector = DatabaseConnector(db_type="sqlite")
db_connector.connect_sqlite("health_data.db")

# 创建数据管道
pipeline = DataPipelineManager(model_integrator, db_connector)

# 处理新患者数据
results = pipeline.process_new_patients("patients", "patient_predictions")

# 生成每日报告
report = pipeline.generate_daily_report()
print(report)
```

#### MySQL/PostgreSQL集成

```python
# MySQL连接
db_connector.connect_mysql(
    host="localhost",
    user="username", 
    password="password",
    database="health_db"
)

# PostgreSQL连接
db_connector.connect_postgresql(
    host="localhost",
    user="username",
    password="password", 
    database="health_db"
)
```

### 2. Excel文件集成

```python
from data_system_integration import ExcelIntegration

# 初始化Excel集成器
excel_integrator = ExcelIntegration(model_integrator)

# 处理Excel文件
output_file = excel_integrator.process_excel_file(
    "patient_data.xlsx",
    "patient_data_with_predictions.xlsx"
)

print(f"预测结果已保存到: {output_file}")
```

### 3. 实时数据流集成

```python
import asyncio
import aiohttp

async def real_time_prediction_stream():
    """实时数据流预测"""
    async with aiohttp.ClientSession() as session:
        while True:
            # 从数据流获取新数据
            new_data = await get_new_patient_data()
            
            # 实时预测
            async with session.post(
                f"{api_url}/predict", 
                json=new_data
            ) as response:
                result = await response.json()
                
                # 处理预测结果
                await process_prediction_result(result)
            
            await asyncio.sleep(1)  # 1秒间隔
```

---

## 📊 监控和告警

### 1. 启动监控系统

```bash
# 启动完整监控服务
python3 monitoring_system.py
```

### 2. 监控指标

#### 系统性能指标
- **CPU使用率**: M2 Ultra 24核利用率
- **内存使用**: 192GB统一内存使用情况
- **温度监控**: M2 Ultra工作温度
- **磁盘I/O**: 存储性能

#### 模型性能指标
- **预测数量**: 累计预测次数
- **响应时间**: 平均预测延迟
- **准确率**: 模型预测准确性
- **置信度**: 预测置信水平

#### 业务指标
- **日均患者**: 每日处理患者数
- **高风险比例**: 高风险患者占比
- **费用分析**: 医疗费用分布

### 3. 告警配置

```python
# 自定义告警阈值
alert_thresholds = {
    'cpu_percent': 80.0,        # CPU使用率超过80%
    'memory_percent': 85.0,     # 内存使用率超过85%
    'temperature': 70.0,        # 温度超过70°C
    'error_rate': 0.05,         # 错误率超过5%
    'response_time_ms': 1000.0  # 响应时间超过1秒
}
```

### 4. 仪表盘

监控系统自动生成实时仪表盘:
- `system_dashboard_*.png` - 系统性能仪表盘
- `model_dashboard_*.png` - 模型性能仪表盘

---

## ⚡ 性能优化

### 1. M2 Ultra优化配置

```python
# 环境变量优化
export OPENBLAS_NUM_THREADS=16
export MKL_NUM_THREADS=16
export VECLIB_MAXIMUM_THREADS=16
export OMP_NUM_THREADS=16
export PYTORCH_ENABLE_MPS_FALLBACK=1

# 内存优化
export MALLOC_ARENA_MAX=2
export PYTHONHASHSEED=0
```

### 2. API性能调优

```python
# uvicorn配置 (生产环境)
uvicorn health_model_api:app \
    --host 0.0.0.0 \
    --port 8080 \
    --workers 4 \           # 利用M2 Ultra多核
    --worker-class uvicorn.workers.UvicornWorker \
    --access-log \
    --log-level info
```

### 3. 批量处理优化

```python
# 批量大小调优
batch_sizes = {
    "small_dataset": 100,      # < 1K records
    "medium_dataset": 500,     # 1K - 10K records  
    "large_dataset": 1000,     # > 10K records
}

# 并行处理
import concurrent.futures

def parallel_batch_predict(data_chunks):
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [
            executor.submit(batch_predict, chunk) 
            for chunk in data_chunks
        ]
        results = [future.result() for future in futures]
    return results
```

---

## 🔧 故障排除

### 常见问题

#### 1. 模型加载失败
```bash
# 检查模型文件
ls -la models/
# 验证模型完整性  
python3 validate_training.py
```

#### 2. API服务无法启动
```bash
# 检查端口占用
lsof -i :8080
# 检查依赖安装
pip list | grep fastapi
```

#### 3. 预测性能慢
```bash
# 检查系统资源
htop
# 验证M2优化
python3 -c "from src.m2_ultra_optimizer import setup_m2_ultra_optimization; setup_m2_ultra_optimization()"
```

#### 4. 内存不足
```bash
# 监控内存使用
python3 -c "import psutil; print(f'内存使用: {psutil.virtual_memory().percent}%')"
# 减少批处理大小
# 启用数据分块处理
```

### 日志分析

```bash
# API服务日志
tail -f health_api.log

# 监控系统日志  
tail -f monitoring.log

# 训练日志
tail -f training.log
```

---

## 📈 性能基准

### M2 Ultra优化性能指标

| 指标 | 数值 | 说明 |
|------|------|------|
| **单次预测延迟** | 12-50ms | 包含特征预处理 |
| **批量处理速度** | 790 样本/秒 | 1000样本批次 |
| **并发支持** | 100+ QPS | 4个worker进程 |
| **内存使用** | < 2GB | 模型+API服务 |
| **CPU利用率** | 16核并行 | M2 Ultra优化 |

### 扩展性说明

- **小规模部署**: 单机API服务，适合 < 1000 QPS
- **中等规模部署**: 负载均衡 + 多实例，适合 < 10000 QPS  
- **大规模部署**: 微服务架构 + 容器化，适合 > 10000 QPS

---

## 📞 技术支持

### 联系方式
- **GitHub**: [BrunoGao/health_train](https://github.com/BrunoGao/health_train)
- **问题反馈**: GitHub Issues
- **文档更新**: 定期更新

### 更新日志
- **v2.0.0**: M2 Ultra优化版本发布
- **v2.1.0**: 监控系统集成 
- **v2.2.0**: 数据系统集成组件

---

*🍎 Powered by Apple M2 Ultra & Claude Code*