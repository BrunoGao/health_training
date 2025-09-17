#!/usr/bin/env python3
"""
模型评估模块 - 全面的模型性能评估、可视化和解释性分析
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve,
    confusion_matrix, classification_report, precision_recall_curve, average_precision_score,
    mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
)
from sklearn.calibration import calibration_curve
import shap
from typing import Dict, List, Tuple, Optional, Any, Union
import joblib
import logging
from pathlib import Path
import warnings
import torch
import torch.nn as nn
warnings.filterwarnings('ignore')

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 设置绘图样式
plt.style.use('default')
sns.set_palette("husl")

class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self, task_type: str = 'classification'):
        """
        初始化评估器
        
        Args:
            task_type: 任务类型 ('classification' 或 'regression')
        """
        self.task_type = task_type
        self.results = {}
        self.plots_dir = Path("./plots")
        self.plots_dir.mkdir(exist_ok=True)
        
        # 设置matplotlib中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
    
    def evaluate_model(self, model: Any, X_test: np.ndarray, y_test: np.ndarray, 
                      model_name: str, class_names: List[str] = None) -> Dict:
        """
        全面评估单个模型
        
        Args:
            model: 训练好的模型
            X_test: 测试特征
            y_test: 测试标签
            model_name: 模型名称
            class_names: 类别名称列表
            
        Returns:
            评估结果字典
        """
        logger.info(f"📊 开始评估模型: {model_name}")
        
        try:
            # 获取预测结果
            if hasattr(model, 'predict'):
                y_pred = model.predict(X_test)
            else:  # PyTorch模型
                model.eval()
                with torch.no_grad():
                    X_tensor = torch.FloatTensor(X_test)
                    outputs = model(X_tensor)
                    if self.task_type == 'classification':
                        y_pred = torch.argmax(outputs, dim=1).numpy()
                    else:
                        y_pred = outputs.squeeze().numpy()
            
            # 获取预测概率（分类任务）
            y_proba = None
            if self.task_type == 'classification':
                if hasattr(model, 'predict_proba'):
                    y_proba = model.predict_proba(X_test)
                elif hasattr(model, 'decision_function'):
                    y_proba = model.decision_function(X_test)
                elif isinstance(model, nn.Module):  # PyTorch模型
                    model.eval()
                    with torch.no_grad():
                        X_tensor = torch.FloatTensor(X_test)
                        outputs = model(X_tensor)
                        y_proba = torch.softmax(outputs, dim=1).numpy()
            
            # 计算评估指标
            if self.task_type == 'classification':
                metrics = self._calculate_classification_metrics(y_test, y_pred, y_proba)
            else:
                metrics = self._calculate_regression_metrics(y_test, y_pred)
            
            # 存储结果
            results = {
                'model': model,
                'metrics': metrics,
                'predictions': y_pred,
                'probabilities': y_proba,
                'true_values': y_test
            }
            
            self.results[model_name] = results
            
            # 打印主要指标
            self._print_key_metrics(model_name, metrics)
            
            logger.info(f"✅ 模型 {model_name} 评估完成")
            
            return results
            
        except Exception as e:
            logger.error(f"❌ 模型 {model_name} 评估失败: {e}")
            return {'error': str(e)}
    
    def _calculate_classification_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                        y_proba: np.ndarray = None) -> Dict:
        """计算分类指标"""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'confusion_matrix': confusion_matrix(y_true, y_pred),
            'classification_report': classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        }
        
        # 二分类特定指标
        if len(np.unique(y_true)) == 2 and y_proba is not None:
            if y_proba.ndim == 2:
                y_score = y_proba[:, 1]  # 取正类概率
            else:
                y_score = y_proba
                
            metrics.update({
                'roc_auc': roc_auc_score(y_true, y_score),
                'average_precision': average_precision_score(y_true, y_score)
            })
        
        # 多分类AUC（如果有概率）
        elif len(np.unique(y_true)) > 2 and y_proba is not None and y_proba.ndim == 2:
            try:
                metrics['roc_auc_ovr'] = roc_auc_score(y_true, y_proba, multi_class='ovr', average='weighted')
                metrics['roc_auc_ovo'] = roc_auc_score(y_true, y_proba, multi_class='ovo', average='weighted')
            except Exception:
                pass
        
        return metrics
    
    def _calculate_regression_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """计算回归指标"""
        metrics = {
            'mae': mean_absolute_error(y_true, y_pred),
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'r2_score': r2_score(y_true, y_pred),
            'mape': mean_absolute_percentage_error(y_true, y_pred) * 100  # 转换为百分比
        }
        
        # 额外指标
        residuals = y_true - y_pred
        metrics.update({
            'mean_residual': np.mean(residuals),
            'std_residual': np.std(residuals),
            'max_error': np.max(np.abs(residuals))
        })
        
        return metrics
    
    def _print_key_metrics(self, model_name: str, metrics: Dict) -> None:
        """打印关键指标"""
        logger.info(f"📈 {model_name} 关键指标:")
        
        if self.task_type == 'classification':
            logger.info(f"  准确率: {metrics['accuracy']:.4f}")
            logger.info(f"  F1分数 (加权): {metrics['f1_weighted']:.4f}")
            logger.info(f"  精确率 (加权): {metrics['precision_weighted']:.4f}")
            logger.info(f"  召回率 (加权): {metrics['recall_weighted']:.4f}")
            
            if 'roc_auc' in metrics:
                logger.info(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        else:
            logger.info(f"  R²分数: {metrics['r2_score']:.4f}")
            logger.info(f"  平均绝对误差: {metrics['mae']:.4f}")
            logger.info(f"  均方根误差: {metrics['rmse']:.4f}")
            logger.info(f"  平均绝对百分比误差: {metrics['mape']:.2f}%")
    
    def plot_confusion_matrix(self, model_name: str, class_names: List[str] = None, 
                            figsize: Tuple[int, int] = (8, 6)) -> None:
        """绘制混淆矩阵"""
        if self.task_type != 'classification' or model_name not in self.results:
            return
        
        cm = self.results[model_name]['metrics']['confusion_matrix']
        
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        # 保存图片
        plt.tight_layout()
        plt.savefig(self.plots_dir / f'confusion_matrix_{model_name}.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_roc_curve(self, model_names: List[str] = None, figsize: Tuple[int, int] = (10, 8)) -> None:
        """绘制ROC曲线"""
        if self.task_type != 'classification':
            return
        
        if model_names is None:
            model_names = list(self.results.keys())
        
        plt.figure(figsize=figsize)
        
        for model_name in model_names:
            if model_name not in self.results:
                continue
                
            result = self.results[model_name]
            if 'probabilities' not in result or result['probabilities'] is None:
                continue
            
            y_true = result['true_values']
            y_proba = result['probabilities']
            
            # 只处理二分类
            if len(np.unique(y_true)) == 2:
                if y_proba.ndim == 2:
                    y_score = y_proba[:, 1]
                else:
                    y_score = y_proba
                
                fpr, tpr, _ = roc_curve(y_true, y_score)
                auc = roc_auc_score(y_true, y_score)
                
                plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 保存图片
        plt.tight_layout()
        plt.savefig(self.plots_dir / 'roc_curves_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_precision_recall_curve(self, model_names: List[str] = None, 
                                  figsize: Tuple[int, int] = (10, 8)) -> None:
        """绘制精确率-召回率曲线"""
        if self.task_type != 'classification':
            return
        
        if model_names is None:
            model_names = list(self.results.keys())
        
        plt.figure(figsize=figsize)
        
        for model_name in model_names:
            if model_name not in self.results:
                continue
                
            result = self.results[model_name]
            if 'probabilities' not in result or result['probabilities'] is None:
                continue
            
            y_true = result['true_values']
            y_proba = result['probabilities']
            
            # 只处理二分类
            if len(np.unique(y_true)) == 2:
                if y_proba.ndim == 2:
                    y_score = y_proba[:, 1]
                else:
                    y_score = y_proba
                
                precision, recall, _ = precision_recall_curve(y_true, y_score)
                ap = average_precision_score(y_true, y_score)
                
                plt.plot(recall, precision, label=f'{model_name} (AP = {ap:.3f})')
        
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curves Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 保存图片
        plt.tight_layout()
        plt.savefig(self.plots_dir / 'pr_curves_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_regression_results(self, model_name: str, figsize: Tuple[int, int] = (12, 4)) -> None:
        """绘制回归结果分析图"""
        if self.task_type != 'regression' or model_name not in self.results:
            return
        
        result = self.results[model_name]
        y_true = result['true_values']
        y_pred = result['predictions']
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # 真实值 vs 预测值
        axes[0].scatter(y_true, y_pred, alpha=0.6)
        axes[0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        axes[0].set_xlabel('True Values')
        axes[0].set_ylabel('Predicted Values')
        axes[0].set_title('True vs Predicted')
        
        # 残差图
        axes[1].scatter(y_pred, residuals, alpha=0.6)
        axes[1].axhline(y=0, color='r', linestyle='--')
        axes[1].set_xlabel('Predicted Values')
        axes[1].set_ylabel('Residuals')
        axes[1].set_title('Residuals vs Predicted')
        
        # 残差直方图
        axes[2].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
        axes[2].set_xlabel('Residuals')
        axes[2].set_ylabel('Frequency')
        axes[2].set_title('Residuals Distribution')
        
        plt.suptitle(f'Regression Analysis - {model_name}')
        plt.tight_layout()
        
        # 保存图片
        plt.savefig(self.plots_dir / f'regression_analysis_{model_name}.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_feature_importance(self, model_name: str, feature_names: List[str], 
                              top_n: int = 20, figsize: Tuple[int, int] = (10, 8)) -> None:
        """绘制特征重要性"""
        if model_name not in self.results:
            return
        
        model = self.results[model_name]['model']
        
        # 获取特征重要性
        importance = None
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_).flatten()
        
        if importance is None:
            logger.warning(f"⚠️ 模型 {model_name} 不支持特征重要性分析")
            return
        
        # 创建特征重要性DataFrame
        importance_df = pd.DataFrame({
            'feature': feature_names[:len(importance)],
            'importance': importance
        }).sort_values('importance', ascending=True).tail(top_n)
        
        # 绘图
        plt.figure(figsize=figsize)
        plt.barh(range(len(importance_df)), importance_df['importance'])
        plt.yticks(range(len(importance_df)), importance_df['feature'])
        plt.xlabel('Feature Importance')
        plt.title(f'Top {top_n} Feature Importance - {model_name}')
        plt.tight_layout()
        
        # 保存图片
        plt.savefig(self.plots_dir / f'feature_importance_{model_name}.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_learning_curve(self, model_name: str, train_scores: List[float], 
                          val_scores: List[float], figsize: Tuple[int, int] = (10, 6)) -> None:
        """绘制学习曲线"""
        plt.figure(figsize=figsize)
        
        epochs = range(1, len(train_scores) + 1)
        plt.plot(epochs, train_scores, 'b-', label='Training Score')
        plt.plot(epochs, val_scores, 'r-', label='Validation Score')
        
        plt.xlabel('Epoch')
        plt.ylabel('Score')
        plt.title(f'Learning Curve - {model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 保存图片
        plt.tight_layout()
        plt.savefig(self.plots_dir / f'learning_curve_{model_name}.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_calibration_curve(self, model_name: str, n_bins: int = 10, 
                             figsize: Tuple[int, int] = (8, 6)) -> None:
        """绘制校准曲线"""
        if self.task_type != 'classification' or model_name not in self.results:
            return
        
        result = self.results[model_name]
        if 'probabilities' not in result or result['probabilities'] is None:
            return
        
        y_true = result['true_values']
        y_proba = result['probabilities']
        
        # 只处理二分类
        if len(np.unique(y_true)) == 2:
            if y_proba.ndim == 2:
                y_score = y_proba[:, 1]
            else:
                y_score = y_proba
            
            fraction_of_positives, mean_predicted_value = calibration_curve(
                y_true, y_score, n_bins=n_bins, strategy='uniform'
            )
            
            plt.figure(figsize=figsize)
            plt.plot(mean_predicted_value, fraction_of_positives, "s-", label=model_name)
            plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
            plt.xlabel('Mean Predicted Probability')
            plt.ylabel('Fraction of Positives')
            plt.title(f'Calibration Curve - {model_name}')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # 保存图片
            plt.tight_layout()
            plt.savefig(self.plots_dir / f'calibration_curve_{model_name}.png', dpi=300, bbox_inches='tight')
            plt.show()
    
    def explain_model_predictions(self, model_name: str, X_test: np.ndarray, 
                                feature_names: List[str], sample_size: int = 100) -> None:
        """使用SHAP解释模型预测"""
        if model_name not in self.results:
            return
        
        model = self.results[model_name]['model']
        
        try:
            logger.info(f"🔍 开始SHAP模型解释: {model_name}")
            
            # 采样数据（SHAP计算可能很慢）
            if len(X_test) > sample_size:
                indices = np.random.choice(len(X_test), sample_size, replace=False)
                X_sample = X_test[indices]
            else:
                X_sample = X_test
            
            # 选择合适的SHAP解释器
            if hasattr(model, 'predict_proba'):  # sklearn模型
                if hasattr(model, 'feature_importances_'):  # 树模型
                    explainer = shap.TreeExplainer(model)
                else:  # 线性模型等
                    explainer = shap.KernelExplainer(model.predict_proba, X_sample[:50])
            else:  # 其他模型
                explainer = shap.KernelExplainer(model.predict, X_sample[:50])
            
            # 计算SHAP值
            shap_values = explainer.shap_values(X_sample)
            
            # 绘制特征重要性总结
            plt.figure(figsize=(10, 8))
            if isinstance(shap_values, list):  # 多分类
                shap.summary_plot(shap_values[1], X_sample, feature_names=feature_names, show=False)
            else:  # 二分类或回归
                shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
            
            plt.title(f'SHAP Feature Importance - {model_name}')
            plt.tight_layout()
            plt.savefig(self.plots_dir / f'shap_summary_{model_name}.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            logger.info("✅ SHAP解释完成")
            
        except Exception as e:
            logger.warning(f"⚠️ SHAP解释失败: {e}")
    
    def compare_models(self, metrics_to_compare: List[str] = None) -> pd.DataFrame:
        """比较多个模型的性能"""
        if not self.results:
            logger.warning("⚠️ 没有可比较的模型结果")
            return pd.DataFrame()
        
        # 默认比较指标
        if metrics_to_compare is None:
            if self.task_type == 'classification':
                metrics_to_compare = ['accuracy', 'f1_weighted', 'precision_weighted', 'recall_weighted']
                if any('roc_auc' in result['metrics'] for result in self.results.values() if 'metrics' in result):
                    metrics_to_compare.append('roc_auc')
            else:
                metrics_to_compare = ['r2_score', 'mae', 'rmse', 'mape']
        
        # 构建比较表
        comparison_data = {}
        for model_name, result in self.results.items():
            if 'metrics' in result:
                model_metrics = {}
                for metric in metrics_to_compare:
                    if metric in result['metrics']:
                        model_metrics[metric] = result['metrics'][metric]
                    else:
                        model_metrics[metric] = np.nan
                comparison_data[model_name] = model_metrics
        
        comparison_df = pd.DataFrame(comparison_data).T
        
        # 排序（分类任务按准确率降序，回归任务按R²降序）
        if self.task_type == 'classification' and 'accuracy' in comparison_df.columns:
            comparison_df = comparison_df.sort_values('accuracy', ascending=False)
        elif self.task_type == 'regression' and 'r2_score' in comparison_df.columns:
            comparison_df = comparison_df.sort_values('r2_score', ascending=False)
        
        # 打印比较结果
        logger.info("📊 模型性能比较:")
        print("\n" + "="*80)
        print(comparison_df.round(4))
        print("="*80)
        
        return comparison_df
    
    def generate_evaluation_report(self, save_path: str = None) -> Dict:
        """生成详细的评估报告"""
        logger.info("📋 生成评估报告...")
        
        report = {
            'task_type': self.task_type,
            'models_evaluated': list(self.results.keys()),
            'evaluation_summary': {}
        }
        
        # 为每个模型生成详细报告
        for model_name, result in self.results.items():
            if 'metrics' in result:
                if self.task_type == 'classification':
                    model_report = {
                        'accuracy': result['metrics'].get('accuracy', 'N/A'),
                        'f1_weighted': result['metrics'].get('f1_weighted', 'N/A'),
                        'precision_weighted': result['metrics'].get('precision_weighted', 'N/A'),
                        'recall_weighted': result['metrics'].get('recall_weighted', 'N/A'),
                        'roc_auc': result['metrics'].get('roc_auc', 'N/A'),
                        'confusion_matrix_shape': result['metrics']['confusion_matrix'].shape if 'confusion_matrix' in result['metrics'] else 'N/A'
                    }
                else:
                    model_report = {
                        'r2_score': result['metrics'].get('r2_score', 'N/A'),
                        'mae': result['metrics'].get('mae', 'N/A'),
                        'rmse': result['metrics'].get('rmse', 'N/A'),
                        'mape': result['metrics'].get('mape', 'N/A')
                    }
                
                report['evaluation_summary'][model_name] = model_report
        
        # 找出最佳模型
        if self.task_type == 'classification':
            best_metric = 'f1_weighted'
        else:
            best_metric = 'r2_score'
        
        best_model = None
        best_score = -float('inf') if self.task_type == 'classification' else -float('inf')
        
        for model_name, summary in report['evaluation_summary'].items():
            if best_metric in summary and isinstance(summary[best_metric], (int, float)):
                if summary[best_metric] > best_score:
                    best_score = summary[best_metric]
                    best_model = model_name
        
        report['best_model'] = {
            'name': best_model,
            'score': best_score,
            'metric': best_metric
        }
        
        # 保存报告
        if save_path:
            import json
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False, default=str)
            logger.info(f"💾 评估报告已保存: {save_path}")
        
        # 打印报告摘要
        logger.info("📈 评估报告摘要:")
        logger.info(f"  任务类型: {report['task_type']}")
        logger.info(f"  评估模型数: {len(report['models_evaluated'])}")
        logger.info(f"  最佳模型: {report['best_model']['name']} ({best_metric}: {report['best_model']['score']:.4f})")
        
        return report
    
    def create_comprehensive_plots(self, feature_names: List[str] = None, 
                                 class_names: List[str] = None) -> None:
        """创建综合评估图表"""
        logger.info("📊 开始创建综合评估图表...")
        
        model_names = list(self.results.keys())
        
        if self.task_type == 'classification':
            # 混淆矩阵
            for model_name in model_names:
                self.plot_confusion_matrix(model_name, class_names)
            
            # ROC曲线比较
            self.plot_roc_curve(model_names)
            
            # PR曲线比较
            self.plot_precision_recall_curve(model_names)
            
            # 校准曲线
            for model_name in model_names:
                self.plot_calibration_curve(model_name)
        
        else:  # regression
            # 回归结果分析
            for model_name in model_names:
                self.plot_regression_results(model_name)
        
        # 特征重要性
        if feature_names:
            for model_name in model_names:
                self.plot_feature_importance(model_name, feature_names)
        
        logger.info("✅ 综合评估图表创建完成")

# 评估工具函数
def evaluate_health_models(models: Dict, X_test: np.ndarray, y_test: np.ndarray, 
                          task_type: str = 'classification', 
                          feature_names: List[str] = None,
                          class_names: List[str] = None) -> ModelEvaluator:
    """
    批量评估健康模型
    
    Args:
        models: 模型字典 {model_name: model}
        X_test: 测试特征
        y_test: 测试标签
        task_type: 任务类型
        feature_names: 特征名称列表
        class_names: 类别名称列表
        
    Returns:
        评估器对象
    """
    logger.info("🚀 开始批量模型评估...")
    
    evaluator = ModelEvaluator(task_type=task_type)
    
    # 评估每个模型
    for model_name, model in models.items():
        evaluator.evaluate_model(model, X_test, y_test, model_name, class_names)
    
    # 比较模型
    comparison_df = evaluator.compare_models()
    
    # 创建综合图表
    evaluator.create_comprehensive_plots(feature_names, class_names)
    
    # 生成报告
    report = evaluator.generate_evaluation_report("./evaluation_report.json")
    
    logger.info("✅ 批量模型评估完成！")
    
    return evaluator

# 命令行接口
def main():
    """主函数 - 命令行接口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="模型评估工具")
    parser.add_argument("--models-dir", required=True, help="模型目录")
    parser.add_argument("--test-data", required=True, help="测试数据CSV文件")
    parser.add_argument("--target-col", required=True, help="目标列名")
    parser.add_argument("--task-type", choices=['classification', 'regression'], 
                       default='classification', help="任务类型")
    
    args = parser.parse_args()
    
    # 加载测试数据
    test_df = pd.read_csv(args.test_data)
    X_test = test_df.drop(columns=[args.target_col])
    y_test = test_df[args.target_col]
    
    # 加载模型
    models = {}
    models_path = Path(args.models_dir)
    
    for model_file in models_path.glob("*.pkl"):
        model_name = model_file.stem
        try:
            model = joblib.load(model_file)
            models[model_name] = model
            logger.info(f"✅ 加载模型: {model_name}")
        except Exception as e:
            logger.error(f"❌ 加载模型 {model_name} 失败: {e}")
    
    # 评估模型
    if models:
        evaluator = evaluate_health_models(models, X_test.values, y_test.values, args.task_type)
        logger.info("🎉 评估完成！")
    else:
        logger.error("❌ 没有找到可用的模型")

if __name__ == "__main__":
    main()