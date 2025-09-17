#!/usr/bin/env python3
"""
模型训练模块 - 多模型训练、超参数优化和模型选择
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import xgboost as xgb
import lightgbm as lgb
from typing import Dict, List, Tuple, Optional, Union, Any
import joblib
import logging
import warnings
from pathlib import Path
import mlflow
import mlflow.sklearn
import mlflow.pytorch
warnings.filterwarnings('ignore')

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class HealthModelTrainer:
    """健康数据模型训练器"""
    
    def __init__(self, task_type: str = 'classification', random_state: int = 42):
        """
        初始化模型训练器
        
        Args:
            task_type: 任务类型 ('classification' 或 'regression')
            random_state: 随机种子
        """
        self.task_type = task_type
        self.random_state = random_state
        self.models = {}
        self.best_model = None
        self.best_score = -float('inf') if task_type == 'classification' else float('inf')
        self.feature_importance = {}
        self.training_history = {}
        self.optimization_params = None  # M2 Ultra优化参数
        
        # 设置随机种子
        np.random.seed(random_state)
        torch.manual_seed(random_state)
        
        # 初始化MLflow
        self._setup_mlflow()
    
    def _setup_mlflow(self):
        """设置MLflow实验追踪"""
        try:
            mlflow.set_experiment("health_assistant_training")
            logger.info("✅ MLflow实验追踪已设置")
        except Exception as e:
            logger.warning(f"⚠️ MLflow设置失败: {e}")
    
    def prepare_data(self, df: pd.DataFrame, target_col: str, 
                    test_size: float = 0.2, val_size: float = 0.1) -> Tuple:
        """
        数据准备和划分
        
        Args:
            df: 输入数据框
            target_col: 目标列名
            test_size: 测试集比例
            val_size: 验证集比例
            
        Returns:
            训练、验证、测试数据集
        """
        logger.info(f"📊 开始数据准备，目标列: {target_col}")
        
        # 特征和目标分离
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # 只保留数值型特征
        numeric_features = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_features]
        
        logger.info(f"  数据集大小: {X_numeric.shape}")
        logger.info(f"  特征数量: {len(numeric_features)}")
        logger.info(f"  目标分布: {y.value_counts().to_dict() if self.task_type == 'classification' else f'均值={y.mean():.2f}, 标准差={y.std():.2f}'}")
        
        # 处理目标变量
        if self.task_type == 'classification':
            # 分类任务：编码标签
            if y.dtype == 'object':
                self.label_encoder = LabelEncoder()
                y_encoded = self.label_encoder.fit_transform(y)
            else:
                y_encoded = y
                self.label_encoder = None
        else:
            # 回归任务：直接使用
            y_encoded = y
            self.label_encoder = None
        
        # 数据集划分
        # 首先分离出测试集
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            X_numeric, y_encoded, 
            test_size=test_size, 
            random_state=self.random_state,
            stratify=y_encoded if self.task_type == 'classification' else None
        )
        
        # 再从剩余数据中分离出验证集
        val_size_adjusted = val_size / (1 - test_size)
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_size_adjusted,
            random_state=self.random_state,
            stratify=y_temp if self.task_type == 'classification' else None
        )
        
        # 特征标准化
        self.scaler = StandardScaler()
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_val_scaled = self.scaler.transform(self.X_val)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        # 保存特征名称
        self.feature_names = list(numeric_features)
        
        logger.info(f"✅ 数据划分完成:")
        logger.info(f"  训练集: {self.X_train.shape}")
        logger.info(f"  验证集: {self.X_val.shape}")
        logger.info(f"  测试集: {self.X_test.shape}")
        
        return (self.X_train_scaled, self.X_val_scaled, self.X_test_scaled, 
                self.y_train, self.y_val, self.y_test)
    
    def get_model_configs(self) -> Dict:
        """获取模型配置"""
        # 获取优化参数
        n_jobs = -1
        if self.optimization_params:
            n_jobs = self.optimization_params.get('n_jobs', -1)
            
        if self.task_type == 'classification':
            # XGBoost Apple Silicon优化配置
            xgb_model = xgb.XGBClassifier(
                random_state=self.random_state,
                tree_method='hist' if self.optimization_params else 'auto',  # Apple Silicon优化
                n_jobs=n_jobs
            )
            
            return {
                'random_forest': {
                    'model': RandomForestClassifier(random_state=self.random_state, n_jobs=n_jobs),
                    'params': {
                        'n_estimators': [50, 100, 200],
                        'max_depth': [None, 10, 20, 30],
                        'min_samples_split': [2, 5, 10],
                        'min_samples_leaf': [1, 2, 4]
                    }
                },
                'xgboost': {
                    'model': xgb_model,
                    'params': {
                        'n_estimators': [100, 200, 300],
                        'max_depth': [3, 6, 9],
                        'learning_rate': [0.01, 0.1, 0.2],
                        'subsample': [0.8, 0.9, 1.0]
                    }
                },
                'lightgbm': {
                    'model': lgb.LGBMClassifier(random_state=self.random_state, verbose=-1, n_jobs=n_jobs),
                    'params': {
                        'n_estimators': [100, 200, 300],
                        'max_depth': [3, 6, 9],
                        'learning_rate': [0.01, 0.1, 0.2],
                        'num_leaves': [31, 50, 100]
                    }
                },
                'logistic_regression': {
                    'model': LogisticRegression(random_state=self.random_state, max_iter=1000, n_jobs=n_jobs),
                    'params': {
                        'C': [0.01, 0.1, 1, 10, 100],
                        'penalty': ['l1', 'l2'],
                        'solver': ['liblinear', 'saga']
                    }
                },
                'svm': {
                    'model': SVC(random_state=self.random_state, probability=True),
                    'params': {
                        'C': [0.1, 1, 10],
                        'kernel': ['rbf', 'linear'],
                        'gamma': ['scale', 'auto']
                    }
                },
                'gradient_boosting': {
                    'model': GradientBoostingClassifier(random_state=self.random_state),
                    'params': {
                        'n_estimators': [100, 200],
                        'max_depth': [3, 5, 7],
                        'learning_rate': [0.01, 0.1, 0.2]
                    }
                }
            }
        else:  # regression
            # XGBoost回归Apple Silicon优化配置
            xgb_reg_model = xgb.XGBRegressor(
                random_state=self.random_state,
                tree_method='hist' if self.optimization_params else 'auto',  # Apple Silicon优化
                n_jobs=n_jobs
            )
            
            return {
                'random_forest': {
                    'model': RandomForestRegressor(random_state=self.random_state, n_jobs=n_jobs),
                    'params': {
                        'n_estimators': [50, 100, 200],
                        'max_depth': [None, 10, 20, 30],
                        'min_samples_split': [2, 5, 10],
                        'min_samples_leaf': [1, 2, 4]
                    }
                },
                'xgboost': {
                    'model': xgb_reg_model,
                    'params': {
                        'n_estimators': [100, 200, 300],
                        'max_depth': [3, 6, 9],
                        'learning_rate': [0.01, 0.1, 0.2],
                        'subsample': [0.8, 0.9, 1.0]
                    }
                },
                'lightgbm': {
                    'model': lgb.LGBMRegressor(random_state=self.random_state, verbose=-1, n_jobs=n_jobs),
                    'params': {
                        'n_estimators': [100, 200, 300],
                        'max_depth': [3, 6, 9],
                        'learning_rate': [0.01, 0.1, 0.2],
                        'num_leaves': [31, 50, 100]
                    }
                },
                'linear_regression': {
                    'model': LinearRegression(),
                    'params': {}
                },
                'ridge': {
                    'model': Ridge(random_state=self.random_state),
                    'params': {
                        'alpha': [0.1, 1, 10, 100]
                    }
                },
                'lasso': {
                    'model': Lasso(random_state=self.random_state),
                    'params': {
                        'alpha': [0.1, 1, 10, 100]
                    }
                },
                'svr': {
                    'model': SVR(),
                    'params': {
                        'C': [0.1, 1, 10],
                        'kernel': ['rbf', 'linear'],
                        'gamma': ['scale', 'auto']
                    }
                }
            }
    
    def train_traditional_models(self, use_hyperparameter_tuning: bool = True) -> Dict:
        """
        训练传统机器学习模型
        
        Args:
            use_hyperparameter_tuning: 是否使用超参数调优
            
        Returns:
            训练结果字典
        """
        logger.info("🤖 开始训练传统机器学习模型...")
        
        model_configs = self.get_model_configs()
        results = {}
        
        for model_name, config in model_configs.items():
            logger.info(f"  训练 {model_name}...")
            
            try:
                with mlflow.start_run(run_name=model_name, nested=True):
                    model = config['model']
                    
                    if use_hyperparameter_tuning and config['params']:
                        # 超参数调优
                        if self.task_type == 'classification':
                            scoring = 'roc_auc' if len(np.unique(self.y_train)) == 2 else 'f1_macro'
                        else:
                            scoring = 'neg_mean_squared_error'
                        
                        # 使用优化参数的n_jobs
                        n_jobs = -1
                        if self.optimization_params:
                            n_jobs = self.optimization_params.get('n_jobs', -1)
                            logger.info(f"  🚀 使用M2优化: {n_jobs}核并行")
                        
                        # 使用RandomizedSearchCV进行超参数搜索
                        search = RandomizedSearchCV(
                            model, config['params'],
                            n_iter=20,
                            cv=5,
                            scoring=scoring,
                            random_state=self.random_state,
                            n_jobs=n_jobs
                        )
                        search.fit(self.X_train_scaled, self.y_train)
                        best_model = search.best_estimator_
                        cv_score = search.best_score_
                        best_params = search.best_params_
                    else:
                        # 直接训练
                        model.fit(self.X_train_scaled, self.y_train)
                        best_model = model
                        
                        # 交叉验证评估
                        if self.task_type == 'classification':
                            scoring = 'roc_auc' if len(np.unique(self.y_train)) == 2 else 'f1_macro'
                        else:
                            scoring = 'neg_mean_squared_error'
                        
                        cv_scores = cross_val_score(model, self.X_train_scaled, self.y_train, cv=5, scoring=scoring)
                        cv_score = cv_scores.mean()
                        best_params = {}
                    
                    # 验证集评估
                    val_predictions = best_model.predict(self.X_val_scaled)
                    val_score = self._calculate_score(self.y_val, val_predictions, best_model)
                    
                    # 记录特征重要性
                    if hasattr(best_model, 'feature_importances_'):
                        importance = best_model.feature_importances_
                        self.feature_importance[model_name] = dict(zip(self.feature_names, importance))
                    
                    # 存储结果
                    results[model_name] = {
                        'model': best_model,
                        'cv_score': cv_score,
                        'val_score': val_score,
                        'best_params': best_params,
                        'predictions': val_predictions
                    }
                    
                    # 记录到MLflow
                    mlflow.log_params(best_params)
                    mlflow.log_metric("cv_score", cv_score)
                    mlflow.log_metric("val_score", val_score)
                    mlflow.sklearn.log_model(best_model, model_name)
                    
                    logger.info(f"    CV Score: {cv_score:.4f}, Val Score: {val_score:.4f}")
                    
                    # 更新最佳模型
                    if self._is_better_score(val_score):
                        self.best_score = val_score
                        self.best_model = best_model
                        self.best_model_name = model_name
                        
            except Exception as e:
                logger.error(f"    ❌ {model_name} 训练失败: {e}")
                results[model_name] = {'error': str(e)}
        
        self.models.update(results)
        logger.info(f"✅ 传统模型训练完成，最佳模型: {getattr(self, 'best_model_name', 'None')}")
        
        return results
    
    def train_neural_network(self, hidden_sizes: List[int] = [64, 32], 
                           epochs: int = 100, batch_size: int = 32,
                           learning_rate: float = 0.001) -> Dict:
        """
        训练神经网络模型
        
        Args:
            hidden_sizes: 隐藏层大小列表
            epochs: 训练轮数
            batch_size: 批次大小
            learning_rate: 学习率
            
        Returns:
            训练结果
        """
        logger.info("🧠 开始训练神经网络模型...")
        
        try:
            with mlflow.start_run(run_name="neural_network", nested=True):
                # 模型定义
                input_size = self.X_train_scaled.shape[1]
                if self.task_type == 'classification':
                    output_size = len(np.unique(self.y_train))
                    model = HealthClassificationNet(input_size, hidden_sizes, output_size)
                    criterion = nn.CrossEntropyLoss()
                else:
                    output_size = 1
                    model = HealthRegressionNet(input_size, hidden_sizes, output_size)
                    criterion = nn.MSELoss()
                
                optimizer = optim.Adam(model.parameters(), lr=learning_rate)
                
                # 数据准备
                X_train_tensor = torch.FloatTensor(self.X_train_scaled)
                y_train_tensor = torch.LongTensor(self.y_train) if self.task_type == 'classification' else torch.FloatTensor(self.y_train)
                X_val_tensor = torch.FloatTensor(self.X_val_scaled)
                y_val_tensor = torch.LongTensor(self.y_val) if self.task_type == 'classification' else torch.FloatTensor(self.y_val)
                
                if self.task_type == 'regression':
                    y_train_tensor = y_train_tensor.unsqueeze(1)
                    y_val_tensor = y_val_tensor.unsqueeze(1)
                
                train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
                train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
                
                # 训练循环
                train_losses = []
                val_scores = []
                
                for epoch in range(epochs):
                    # 训练阶段
                    model.train()
                    epoch_loss = 0
                    
                    for batch_X, batch_y in train_loader:
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        loss = criterion(outputs, batch_y)
                        loss.backward()
                        optimizer.step()
                        epoch_loss += loss.item()
                    
                    avg_loss = epoch_loss / len(train_loader)
                    train_losses.append(avg_loss)
                    
                    # 验证阶段
                    if epoch % 10 == 0:
                        model.eval()
                        with torch.no_grad():
                            val_outputs = model(X_val_tensor)
                            
                            if self.task_type == 'classification':
                                val_predictions = torch.argmax(val_outputs, dim=1).numpy()
                            else:
                                val_predictions = val_outputs.squeeze().numpy()
                            
                            val_score = self._calculate_score(self.y_val, val_predictions, model)
                            val_scores.append(val_score)
                        
                        logger.info(f"    Epoch {epoch}: Loss={avg_loss:.4f}, Val Score={val_score:.4f}")
                
                # 最终评估
                model.eval()
                with torch.no_grad():
                    val_outputs = model(X_val_tensor)
                    if self.task_type == 'classification':
                        val_predictions = torch.argmax(val_outputs, dim=1).numpy()
                    else:
                        val_predictions = val_outputs.squeeze().numpy()
                    
                    final_val_score = self._calculate_score(self.y_val, val_predictions, model)
                
                # 存储结果
                nn_results = {
                    'model': model,
                    'val_score': final_val_score,
                    'train_losses': train_losses,
                    'val_scores': val_scores,
                    'predictions': val_predictions
                }
                
                # 记录到MLflow
                mlflow.log_params({
                    'hidden_sizes': hidden_sizes,
                    'epochs': epochs,
                    'batch_size': batch_size,
                    'learning_rate': learning_rate
                })
                mlflow.log_metric("final_val_score", final_val_score)
                mlflow.pytorch.log_model(model, "neural_network")
                
                # 更新最佳模型
                if self._is_better_score(final_val_score):
                    self.best_score = final_val_score
                    self.best_model = model
                    self.best_model_name = "neural_network"
                
                self.models['neural_network'] = nn_results
                
                logger.info(f"✅ 神经网络训练完成，最终验证分数: {final_val_score:.4f}")
                
                return nn_results
                
        except Exception as e:
            logger.error(f"❌ 神经网络训练失败: {e}")
            return {'error': str(e)}
    
    def _calculate_score(self, y_true: np.ndarray, y_pred: np.ndarray, model: Any) -> float:
        """计算模型评分"""
        if self.task_type == 'classification':
            if len(np.unique(y_true)) == 2:
                # 二分类：使用ROC-AUC
                if hasattr(model, 'predict_proba'):
                    y_proba = model.predict_proba(self.X_val_scaled)[:, 1]
                    return roc_auc_score(y_true, y_proba)
                else:
                    return f1_score(y_true, y_pred, average='weighted')
            else:
                # 多分类：使用F1-score
                return f1_score(y_true, y_pred, average='weighted')
        else:
            # 回归：使用负MSE（越大越好）
            return -mean_squared_error(y_true, y_pred)
    
    def _is_better_score(self, score: float) -> bool:
        """判断是否是更好的分数"""
        if self.task_type == 'classification':
            return score > self.best_score
        else:
            return score > self.best_score  # 注意：回归用的是负MSE，所以越大越好
    
    def ensemble_models(self, method: str = 'voting') -> Dict:
        """
        集成模型
        
        Args:
            method: 集成方法 ('voting', 'stacking')
            
        Returns:
            集成模型结果
        """
        logger.info(f"🤝 开始模型集成，方法: {method}")
        
        # 选择表现较好的模型
        valid_models = {name: info for name, info in self.models.items() 
                       if 'model' in info and 'error' not in info}
        
        if len(valid_models) < 2:
            logger.warning("⚠️ 可用模型数量不足，无法进行集成")
            return {}
        
        try:
            if method == 'voting':
                from sklearn.ensemble import VotingClassifier, VotingRegressor
                
                # 准备基础模型
                base_models = [(name, info['model']) for name, info in valid_models.items() 
                              if name != 'neural_network']  # 暂时排除神经网络
                
                if self.task_type == 'classification':
                    ensemble = VotingClassifier(base_models, voting='soft')
                else:
                    ensemble = VotingRegressor(base_models)
                
                # 训练集成模型
                ensemble.fit(self.X_train_scaled, self.y_train)
                
                # 验证集评估
                val_predictions = ensemble.predict(self.X_val_scaled)
                val_score = self._calculate_score(self.y_val, val_predictions, ensemble)
                
                ensemble_results = {
                    'model': ensemble,
                    'val_score': val_score,
                    'predictions': val_predictions,
                    'base_models': list(valid_models.keys())
                }
                
                # 更新最佳模型
                if self._is_better_score(val_score):
                    self.best_score = val_score
                    self.best_model = ensemble
                    self.best_model_name = f"ensemble_{method}"
                
                self.models[f'ensemble_{method}'] = ensemble_results
                
                logger.info(f"✅ {method}集成完成，验证分数: {val_score:.4f}")
                
                return ensemble_results
                
        except Exception as e:
            logger.error(f"❌ 模型集成失败: {e}")
            return {'error': str(e)}
    
    def evaluate_final_model(self) -> Dict:
        """在测试集上评估最终模型"""
        if self.best_model is None:
            logger.error("❌ 没有可用的最佳模型")
            return {}
        
        logger.info(f"🎯 在测试集上评估最佳模型: {getattr(self, 'best_model_name', 'Unknown')}")
        
        try:
            # 测试集预测
            if hasattr(self.best_model, 'predict'):
                test_predictions = self.best_model.predict(self.X_test_scaled)
            else:  # 神经网络
                self.best_model.eval()
                with torch.no_grad():
                    X_test_tensor = torch.FloatTensor(self.X_test_scaled)
                    test_outputs = self.best_model(X_test_tensor)
                    
                    if self.task_type == 'classification':
                        test_predictions = torch.argmax(test_outputs, dim=1).numpy()
                    else:
                        test_predictions = test_outputs.squeeze().numpy()
            
            # 计算测试集指标
            if self.task_type == 'classification':
                metrics = {
                    'accuracy': accuracy_score(self.y_test, test_predictions),
                    'precision': precision_score(self.y_test, test_predictions, average='weighted'),
                    'recall': recall_score(self.y_test, test_predictions, average='weighted'),
                    'f1_score': f1_score(self.y_test, test_predictions, average='weighted')
                }
                
                # 如果是二分类，计算ROC-AUC
                if len(np.unique(self.y_test)) == 2 and hasattr(self.best_model, 'predict_proba'):
                    test_proba = self.best_model.predict_proba(self.X_test_scaled)[:, 1]
                    metrics['roc_auc'] = roc_auc_score(self.y_test, test_proba)
                    
            else:
                metrics = {
                    'mae': mean_absolute_error(self.y_test, test_predictions),
                    'mse': mean_squared_error(self.y_test, test_predictions),
                    'rmse': np.sqrt(mean_squared_error(self.y_test, test_predictions)),
                    'r2_score': r2_score(self.y_test, test_predictions)
                }
            
            logger.info("📊 测试集评估结果:")
            for metric, value in metrics.items():
                logger.info(f"  {metric}: {value:.4f}")
            
            return {
                'metrics': metrics,
                'predictions': test_predictions,
                'model_name': getattr(self, 'best_model_name', 'Unknown')
            }
            
        except Exception as e:
            logger.error(f"❌ 测试集评估失败: {e}")
            return {'error': str(e)}
    
    def save_models(self, save_dir: str = "./models") -> None:
        """保存训练好的模型"""
        save_path = Path(save_dir)
        save_path.mkdir(exist_ok=True)
        
        logger.info(f"💾 开始保存模型到: {save_path}")
        
        try:
            # 保存最佳模型
            if self.best_model is not None:
                if hasattr(self.best_model, 'state_dict'):  # PyTorch模型
                    torch.save(self.best_model.state_dict(), save_path / "best_model.pth")
                    # 保存模型结构信息
                    model_info = {
                        'model_type': 'neural_network',
                        'input_size': self.X_train_scaled.shape[1],
                        'task_type': self.task_type
                    }
                    joblib.dump(model_info, save_path / "model_info.pkl")
                else:  # Scikit-learn模型
                    joblib.dump(self.best_model, save_path / "best_model.pkl")
                
                logger.info(f"✅ 最佳模型已保存: {getattr(self, 'best_model_name', 'Unknown')}")
            
            # 保存特征缩放器
            joblib.dump(self.scaler, save_path / "feature_scaler.pkl")
            
            # 保存特征名称
            joblib.dump(self.feature_names, save_path / "feature_names.pkl")
            
            # 保存标签编码器（如果有）
            if self.label_encoder is not None:
                joblib.dump(self.label_encoder, save_path / "label_encoder.pkl")
            
            # 保存特征重要性
            if self.feature_importance:
                joblib.dump(self.feature_importance, save_path / "feature_importance.pkl")
            
            # 保存训练配置
            config = {
                'task_type': self.task_type,
                'random_state': self.random_state,
                'best_model_name': getattr(self, 'best_model_name', None),
                'best_score': self.best_score,
                'feature_count': len(self.feature_names)
            }
            joblib.dump(config, save_path / "training_config.pkl")
            
            logger.info("✅ 所有相关文件已保存")
            
        except Exception as e:
            logger.error(f"❌ 保存模型失败: {e}")
    
    def generate_training_report(self) -> Dict:
        """生成训练报告"""
        report = {
            'task_type': self.task_type,
            'data_info': {
                'train_samples': len(self.y_train),
                'val_samples': len(self.y_val),
                'test_samples': len(self.y_test),
                'feature_count': len(self.feature_names)
            },
            'models_trained': list(self.models.keys()),
            'best_model': {
                'name': getattr(self, 'best_model_name', None),
                'score': self.best_score
            },
            'model_scores': {
                name: info.get('val_score', 'N/A') 
                for name, info in self.models.items() 
                if 'val_score' in info
            }
        }
        
        logger.info("📋 训练报告:")
        logger.info(f"  任务类型: {report['task_type']}")
        logger.info(f"  数据规模: 训练{report['data_info']['train_samples']}, 验证{report['data_info']['val_samples']}, 测试{report['data_info']['test_samples']}")
        logger.info(f"  特征数量: {report['data_info']['feature_count']}")
        logger.info(f"  训练模型: {report['models_trained']}")
        logger.info(f"  最佳模型: {report['best_model']['name']} (分数: {report['best_model']['score']:.4f})")
        
        return report

# 神经网络模型定义
class HealthClassificationNet(nn.Module):
    """健康分类神经网络"""
    def __init__(self, input_size: int, hidden_sizes: List[int], output_size: int):
        super(HealthClassificationNet, self).__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.BatchNorm1d(hidden_size)
            ])
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, output_size))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)

class HealthRegressionNet(nn.Module):
    """健康回归神经网络"""
    def __init__(self, input_size: int, hidden_sizes: List[int], output_size: int):
        super(HealthRegressionNet, self).__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.BatchNorm1d(hidden_size)
            ])
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, output_size))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)

# 主训练函数
def train_health_models(df: pd.DataFrame, target_col: str, task_type: str = 'classification', 
                       optimization_params: Optional[Dict] = None) -> HealthModelTrainer:
    """
    完整的健康模型训练流程
    
    Args:
        df: 输入数据框
        target_col: 目标列名
        task_type: 任务类型
        optimization_params: M2 Ultra优化参数
        
    Returns:
        训练器对象
    """
    if optimization_params:
        logger.info("🚀 开始M2 Ultra优化的健康模型训练流程...")
    else:
        logger.info("🚀 开始完整的健康模型训练流程...")
    
    # 初始化训练器
    trainer = HealthModelTrainer(task_type=task_type)
    trainer.optimization_params = optimization_params  # 传递优化参数
    
    # 数据准备
    trainer.prepare_data(df, target_col)
    
    # 训练传统模型 (使用优化参数)
    trainer.train_traditional_models(use_hyperparameter_tuning=True)
    
    # 训练神经网络 (如果有GPU/MPS支持)
    if optimization_params and optimization_params.get('device', 'cpu') != 'cpu':
        logger.info("⚡ 使用GPU/MPS加速训练神经网络")
    trainer.train_neural_network()
    
    # 模型集成
    trainer.ensemble_models(method='voting')
    
    # 最终评估
    final_results = trainer.evaluate_final_model()
    
    # 生成报告
    report = trainer.generate_training_report()
    
    # 保存模型
    trainer.save_models()
    
    logger.info("✅ 完整训练流程完成！")
    
    return trainer

# 命令行接口
def main():
    """主函数 - 命令行接口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="健康数据模型训练工具")
    parser.add_argument("--input-file", required=True, help="输入CSV文件")
    parser.add_argument("--target-col", required=True, help="目标列名")
    parser.add_argument("--task-type", choices=['classification', 'regression'], 
                       default='classification', help="任务类型")
    parser.add_argument("--output-dir", default="./models", help="模型输出目录")
    
    args = parser.parse_args()
    
    # 读取数据
    df = pd.read_csv(args.input_file)
    
    # 训练模型
    trainer = train_health_models(df, args.target_col, args.task_type)
    
    # 保存模型
    trainer.save_models(args.output_dir)
    
    logger.info(f"🎉 训练完成！模型已保存到: {args.output_dir}")

if __name__ == "__main__":
    main()