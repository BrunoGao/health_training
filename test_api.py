#!/usr/bin/env python3
"""
API测试脚本
"""

import requests
import json

API_BASE_URL = "http://localhost:8000"

def test_api_endpoints():
    """测试API接口"""
    print("🧪 开始测试健康助手API接口")
    print("="*50)
    
    # 测试根路径
    print("\n1. 测试根路径 (/)")
    try:
        response = requests.get(f"{API_BASE_URL}/")
        print(f"状态码: {response.status_code}")
        print(f"响应: {response.json()}")
    except Exception as e:
        print(f"错误: {e}")
    
    # 测试健康检查
    print("\n2. 测试健康检查 (/health)")
    try:
        response = requests.get(f"{API_BASE_URL}/health")
        print(f"状态码: {response.status_code}")
        print(f"响应: {response.json()}")
    except Exception as e:
        print(f"错误: {e}")
    
    # 测试预测接口
    test_cases = [
        {
            "name": "健康年轻人",
            "data": {
                "age": 25,
                "gender": "F",
                "height": 165,
                "weight": 55,
                "heart_rate": 70,
                "systolic_bp": 110,
                "diastolic_bp": 70,
                "oxygen_saturation": 99,
                "body_temperature": 36.5,
                "glucose": 85,
                "respiratory_rate": 15
            }
        },
        {
            "name": "高风险中年人",
            "data": {
                "age": 55,
                "gender": "M",
                "height": 175,
                "weight": 90,
                "heart_rate": 85,
                "systolic_bp": 150,
                "diastolic_bp": 95,
                "oxygen_saturation": 96,
                "body_temperature": 36.8,
                "glucose": 140,
                "respiratory_rate": 18
            }
        },
        {
            "name": "老年人",
            "data": {
                "age": 70,
                "gender": "F",
                "height": 160,
                "weight": 65,
                "heart_rate": 75,
                "systolic_bp": 135,
                "diastolic_bp": 85,
                "oxygen_saturation": 97,
                "body_temperature": 36.4,
                "glucose": 110,
                "respiratory_rate": 17
            }
        }
    ]
    
    print("\n3. 测试预测接口 (/predict)")
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n3.{i} 测试案例: {test_case['name']}")
        try:
            response = requests.post(
                f"{API_BASE_URL}/predict",
                json=test_case["data"],
                headers={"Content-Type": "application/json"}
            )
            print(f"状态码: {response.status_code}")
            
            if response.status_code == 200:
                result = response.json()
                print(f"预测风险: {result['risk_level']}")
                print(f"置信度: {result['confidence']:.3f}")
                print(f"风险评分: {result['risk_score']}")
                print(f"BMI: {result['health_metrics']['bmi']}")
                print(f"建议数量: {len(result['recommendations'])}")
                print(f"主要建议: {result['recommendations'][0]}")
            else:
                print(f"错误响应: {response.text}")
                
        except Exception as e:
            print(f"请求错误: {e}")
    
    print("\n🎉 API测试完成！")

if __name__ == "__main__":
    test_api_endpoints()