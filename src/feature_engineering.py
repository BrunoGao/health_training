#!/usr/bin/env python3
"""
特征工程模块 - 健康数据特征提取、衍生变量创建和特征选择
"""

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif, f_regression, mutual_info_classif
from sklearn.decomposition import PCA
from typing import Dict, List, Tuple, Optional, Union
import logging
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MedicalFeatureEngineer:
    """医学特征工程器"""
    
    def __init__(self):
        """初始化特征工程器"""
        
        # 医学计算公式和参数
        self.medical_formulas = {
            'bmi_categories': {
                'bins': [0, 18.5, 25, 30, 35, float('inf')],
                'labels': ['underweight', 'normal', 'overweight', 'obese_1', 'obese_2']
            },
            'bp_categories': {
                'normal': {'sys': (90, 120), 'dia': (60, 80)},
                'elevated': {'sys': (120, 130), 'dia': (60, 80)},
                'stage1': {'sys': (130, 140), 'dia': (80, 90)},
                'stage2': {'sys': (140, 180), 'dia': (90, 120)},
                'crisis': {'sys': (180, float('inf')), 'dia': (120, float('inf'))}
            },
            'heart_rate_zones': {
                'resting': (50, 70),
                'fat_burn': (70, 85),
                'aerobic': (85, 100),
                'anaerobic': (100, 120),
                'max': (120, 200)
            }
        }
        
        # 特征缩放器
        self.scalers = {
            'standard': StandardScaler(),
            'minmax': MinMaxScaler()
        }
        
        # 编码器
        self.encoders = {}
    
    def create_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        创建衍生医学特征
        
        Args:
            df: 输入数据框
            
        Returns:
            包含衍生特征的数据框
        """
        df_features = df.copy()
        logger.info("🔧 开始创建衍生医学特征...")
        
        # 1. 心血管特征
        df_features = self._create_cardiovascular_features(df_features)
        
        # 2. 身体成分特征
        df_features = self._create_body_composition_features(df_features)
        
        # 3. 代谢特征
        df_features = self._create_metabolic_features(df_features)
        
        # 4. 呼吸系统特征
        df_features = self._create_respiratory_features(df_features)
        
        # 5. 健康风险评分
        df_features = self._create_health_risk_scores(df_features)
        
        # 6. 医学分类特征
        df_features = self._create_medical_categories(df_features)
        
        new_features = len(df_features.columns) - len(df.columns)
        logger.info(f"✅ 衍生特征创建完成，新增 {new_features} 个特征")
        
        return df_features
    
    def _create_cardiovascular_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """创建心血管相关特征"""
        logger.info("  📈 创建心血管特征...")
        
        # 平均动脉压 (MAP)
        if all(col in df.columns for col in ['systolic_bp', 'diastolic_bp']):
            df['mean_arterial_pressure'] = (df['systolic_bp'] + 2 * df['diastolic_bp']) / 3
            
            # 脉压差
            df['pulse_pressure'] = df['systolic_bp'] - df['diastolic_bp']
            
            # 血压比值
            df['bp_ratio'] = df['systolic_bp'] / df['diastolic_bp']
            
            # 血压乘积（心脏负荷指标）
            df['rate_pressure_product'] = df.get('heart_rate', 70) * df['systolic_bp']
        
        # 心率变异性相关特征
        if 'heart_rate' in df.columns:
            # 心率区间分类
            df['hr_zone'] = self._categorize_heart_rate(df['heart_rate'])
            
            # 年龄调整的最大心率百分比
            if 'age' in df.columns:
                max_hr = 220 - df['age']
                df['hr_reserve'] = max_hr - df['heart_rate']
                df['hr_max_percentage'] = df['heart_rate'] / max_hr * 100
        
        return df
    
    def _create_body_composition_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """创建身体成分特征"""
        logger.info("  📏 创建身体成分特征...")
        
        # BMI和相关指标
        if all(col in df.columns for col in ['weight', 'height']):
            # BMI计算（假设weight是kg，height是cm）
            height_m = df['height'] / 100
            df['bmi'] = df['weight'] / (height_m ** 2)
            
            # BMI分类
            df['bmi_category'] = pd.cut(
                df['bmi'],
                bins=self.medical_formulas['bmi_categories']['bins'],
                labels=self.medical_formulas['bmi_categories']['labels'],
                include_lowest=True
            )
            
            # 理想体重 (Devine公式)
            if 'gender' in df.columns:
                df['ideal_weight'] = df.apply(self._calculate_ideal_weight, axis=1)
                df['weight_deviation'] = df['weight'] - df['ideal_weight']
                df['weight_deviation_percentage'] = (df['weight_deviation'] / df['ideal_weight']) * 100
            else:
                # 没有性别信息时使用平均值
                df['ideal_weight'] = 50 + 2.3 * ((df['height'] - 152.4) / 2.54)
                df['weight_deviation'] = df['weight'] - df['ideal_weight']
            
            # 体表面积 (Du Bois公式)
            df['body_surface_area'] = 0.007184 * (df['weight'] ** 0.425) * (df['height'] ** 0.725)
        
        return df
    
    def _create_metabolic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """创建代谢相关特征"""
        logger.info("  🧬 创建代谢特征...")
        
        # 血糖相关特征
        if 'glucose' in df.columns:
            # 血糖分类
            df['glucose_category'] = pd.cut(
                df['glucose'],
                bins=[0, 70, 99, 125, 200, float('inf')],
                labels=['hypoglycemia', 'normal', 'prediabetic', 'diabetic', 'severe_diabetic']
            )
            
            # 血糖风险评分
            df['glucose_risk_score'] = np.where(df['glucose'] < 70, 2,  # 低血糖
                                      np.where(df['glucose'] <= 99, 0,  # 正常
                                      np.where(df['glucose'] <= 125, 1,  # 前驱糖尿病
                                      np.where(df['glucose'] <= 200, 2, 3))))  # 糖尿病
        
        # 基础代谢率估算 (Harris-Benedict公式)
        if all(col in df.columns for col in ['weight', 'height', 'age']):
            if 'gender' in df.columns:
                df['bmr'] = df.apply(self._calculate_bmr, axis=1)
            else:
                # 没有性别信息时使用平均公式
                df['bmr'] = 88.362 + (13.397 * df['weight']) + (4.799 * df['height']) - (5.677 * df['age'])
        
        return df
    
    def _create_respiratory_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """创建呼吸系统特征"""
        logger.info("  🫁 创建呼吸系统特征...")
        
        # 血氧饱和度特征
        if 'oxygen_saturation' in df.columns:
            # 血氧分类
            df['oxygen_category'] = pd.cut(
                df['oxygen_saturation'],
                bins=[0, 88, 92, 95, 100],
                labels=['severe_hypoxia', 'moderate_hypoxia', 'mild_hypoxia', 'normal']
            )
            
            # 血氧风险评分
            df['oxygen_risk_score'] = np.where(df['oxygen_saturation'] < 88, 3,  # 严重缺氧
                                     np.where(df['oxygen_saturation'] < 92, 2,  # 中度缺氧
                                     np.where(df['oxygen_saturation'] < 95, 1, 0)))  # 轻度缺氧/正常
        
        # 呼吸频率特征
        if 'respiratory_rate' in df.columns:
            # 呼吸频率分类
            df['respiratory_category'] = pd.cut(
                df['respiratory_rate'],
                bins=[0, 12, 16, 20, 25, float('inf')],
                labels=['bradypnea', 'normal_low', 'normal_high', 'tachypnea', 'severe_tachypnea']
            )
        
        return df
    
    def _create_health_risk_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        """创建综合健康风险评分"""
        logger.info("  ⚡ 创建健康风险评分...")
        
        # 心血管风险评分
        cv_risk = np.zeros(len(df))
        
        # 高血压风险
        if all(col in df.columns for col in ['systolic_bp', 'diastolic_bp']):
            hypertension = (df['systolic_bp'] >= 140) | (df['diastolic_bp'] >= 90)
            cv_risk += hypertension.astype(int) * 2
            
            # 血压分期
            df['bp_stage'] = self._categorize_blood_pressure(df)
        
        # 肥胖风险
        if 'bmi' in df.columns:
            obesity = df['bmi'] >= 30
            cv_risk += obesity.astype(int) * 1.5
            
            overweight = (df['bmi'] >= 25) & (df['bmi'] < 30)
            cv_risk += overweight.astype(int) * 0.5
        
        # 心率异常风险
        if 'heart_rate' in df.columns:
            hr_abnormal = (df['heart_rate'] < 50) | (df['heart_rate'] > 100)
            cv_risk += hr_abnormal.astype(int) * 1
        
        # 年龄风险
        if 'age' in df.columns:
            age_risk = np.where(df['age'] >= 65, 2,
                       np.where(df['age'] >= 45, 1, 0))
            cv_risk += age_risk
        
        df['cardiovascular_risk_score'] = cv_risk
        
        # 糖尿病风险评分
        diabetes_risk = np.zeros(len(df))
        
        if 'glucose' in df.columns:
            glucose_risk = np.where(df['glucose'] >= 126, 3,
                           np.where(df['glucose'] >= 100, 1, 0))
            diabetes_risk += glucose_risk
        
        if 'bmi' in df.columns:
            bmi_risk = np.where(df['bmi'] >= 30, 2,
                       np.where(df['bmi'] >= 25, 1, 0))
            diabetes_risk += bmi_risk
        
        df['diabetes_risk_score'] = diabetes_risk
        
        # 综合健康风险评分
        df['overall_health_risk'] = df.get('cardiovascular_risk_score', 0) + df.get('diabetes_risk_score', 0)
        
        return df
    
    def _create_medical_categories(self, df: pd.DataFrame) -> pd.DataFrame:
        """创建医学分类特征"""
        logger.info("  🏥 创建医学分类特征...")
        
        # 整体健康状态分类
        if 'overall_health_risk' in df.columns:
            df['health_status'] = pd.cut(
                df['overall_health_risk'],
                bins=[-float('inf'), 2, 5, 8, float('inf')],
                labels=['healthy', 'at_risk', 'high_risk', 'critical']
            )
        
        # 年龄组分类
        if 'age' in df.columns:
            df['age_group'] = pd.cut(
                df['age'],
                bins=[0, 18, 30, 45, 60, 75, float('inf')],
                labels=['pediatric', 'young_adult', 'adult', 'middle_aged', 'senior', 'elderly']
            )
        
        return df
    
    def _categorize_heart_rate(self, heart_rate: pd.Series) -> pd.Series:
        """心率区间分类"""
        conditions = [
            heart_rate.between(50, 70),
            heart_rate.between(70, 85),
            heart_rate.between(85, 100),
            heart_rate.between(100, 120),
            heart_rate.between(120, 200)
        ]
        choices = ['resting', 'fat_burn', 'aerobic', 'anaerobic', 'max']
        return pd.Series(np.select(conditions, choices, default='abnormal'), index=heart_rate.index)
    
    def _categorize_blood_pressure(self, df: pd.DataFrame) -> pd.Series:
        """血压分期分类"""
        if not all(col in df.columns for col in ['systolic_bp', 'diastolic_bp']):
            return pd.Series(['unknown'] * len(df), index=df.index)
        
        sys_bp = df['systolic_bp']
        dia_bp = df['diastolic_bp']
        
        conditions = [
            (sys_bp < 120) & (dia_bp < 80),
            (sys_bp.between(120, 129)) & (dia_bp < 80),
            (sys_bp.between(130, 139)) | (dia_bp.between(80, 89)),
            (sys_bp.between(140, 179)) | (dia_bp.between(90, 119)),
            (sys_bp >= 180) | (dia_bp >= 120)
        ]
        choices = ['normal', 'elevated', 'stage1', 'stage2', 'crisis']
        
        return pd.Series(np.select(conditions, choices, default='unknown'), index=df.index)
    
    def _calculate_ideal_weight(self, row) -> float:
        """计算理想体重 (Devine公式)"""
        height_inch = row['height'] / 2.54  # cm to inches
        
        if 'gender' in row and row['gender'].lower() in ['m', 'male', '男']:
            return 50 + 2.3 * (height_inch - 60)
        else:  # female or unknown
            return 45.5 + 2.3 * (height_inch - 60)
    
    def _calculate_bmr(self, row) -> float:
        """计算基础代谢率 (Harris-Benedict公式)"""
        if 'gender' in row and row['gender'].lower() in ['m', 'male', '男']:
            return 88.362 + (13.397 * row['weight']) + (4.799 * row['height']) - (5.677 * row['age'])
        else:  # female or unknown
            return 447.593 + (9.247 * row['weight']) + (3.098 * row['height']) - (4.330 * row['age'])
    
    def create_time_features(self, df: pd.DataFrame, timestamp_col: str = 'timestamp') -> pd.DataFrame:
        """
        创建时间特征
        
        Args:
            df: 输入数据框
            timestamp_col: 时间戳列名
            
        Returns:
            包含时间特征的数据框
        """
        if timestamp_col not in df.columns:
            logger.warning(f"⚠️ 时间列 {timestamp_col} 不存在，跳过时间特征创建")
            return df
        
        df_time = df.copy()
        logger.info("🕐 开始创建时间特征...")
        
        # 确保时间列为datetime类型
        df_time[timestamp_col] = pd.to_datetime(df_time[timestamp_col])
        
        # 基础时间特征
        df_time['year'] = df_time[timestamp_col].dt.year
        df_time['month'] = df_time[timestamp_col].dt.month
        df_time['day'] = df_time[timestamp_col].dt.day
        df_time['hour'] = df_time[timestamp_col].dt.hour
        df_time['minute'] = df_time[timestamp_col].dt.minute
        df_time['day_of_week'] = df_time[timestamp_col].dt.dayofweek
        df_time['day_of_year'] = df_time[timestamp_col].dt.dayofyear
        df_time['week_of_year'] = df_time[timestamp_col].dt.isocalendar().week
        
        # 时间段分类
        df_time['time_period'] = pd.cut(
            df_time['hour'],
            bins=[0, 6, 12, 18, 24],
            labels=['night', 'morning', 'afternoon', 'evening'],
            include_lowest=True
        )
        
        # 工作日/周末
        df_time['is_weekend'] = df_time['day_of_week'].isin([5, 6]).astype(int)
        
        # 季节
        df_time['season'] = df_time['month'].map({
            12: 'winter', 1: 'winter', 2: 'winter',
            3: 'spring', 4: 'spring', 5: 'spring',
            6: 'summer', 7: 'summer', 8: 'summer',
            9: 'autumn', 10: 'autumn', 11: 'autumn'
        })
        
        # 周期性特征 (正弦余弦编码)
        df_time['hour_sin'] = np.sin(2 * np.pi * df_time['hour'] / 24)
        df_time['hour_cos'] = np.cos(2 * np.pi * df_time['hour'] / 24)
        df_time['day_sin'] = np.sin(2 * np.pi * df_time['day_of_week'] / 7)
        df_time['day_cos'] = np.cos(2 * np.pi * df_time['day_of_week'] / 7)
        df_time['month_sin'] = np.sin(2 * np.pi * df_time['month'] / 12)
        df_time['month_cos'] = np.cos(2 * np.pi * df_time['month'] / 12)
        
        logger.info("✅ 时间特征创建完成")
        return df_time
    
    def create_statistical_features(self, df: pd.DataFrame, group_col: str = None, 
                                  window_size: int = 24) -> pd.DataFrame:
        """
        创建统计特征
        
        Args:
            df: 输入数据框
            group_col: 分组列名（如患者ID）
            window_size: 窗口大小
            
        Returns:
            包含统计特征的数据框
        """
        df_stats = df.copy()
        logger.info("📊 开始创建统计特征...")
        
        # 选择数值列
        numeric_cols = df_stats.select_dtypes(include=[np.number]).columns
        vital_cols = [col for col in numeric_cols if any(vital in col.lower() for vital in 
                     ['heart_rate', 'bp', 'temperature', 'oxygen', 'glucose'])]
        
        if group_col and group_col in df_stats.columns:
            # 分组统计特征
            for col in vital_cols:
                # 滚动窗口统计
                df_stats[f'{col}_rolling_mean'] = df_stats.groupby(group_col)[col].transform(
                    lambda x: x.rolling(window=window_size, min_periods=1).mean()
                )
                df_stats[f'{col}_rolling_std'] = df_stats.groupby(group_col)[col].transform(
                    lambda x: x.rolling(window=window_size, min_periods=1).std()
                )
                df_stats[f'{col}_rolling_min'] = df_stats.groupby(group_col)[col].transform(
                    lambda x: x.rolling(window=window_size, min_periods=1).min()
                )
                df_stats[f'{col}_rolling_max'] = df_stats.groupby(group_col)[col].transform(
                    lambda x: x.rolling(window=window_size, min_periods=1).max()
                )
                
                # 变化率
                df_stats[f'{col}_pct_change'] = df_stats.groupby(group_col)[col].pct_change()
                df_stats[f'{col}_diff'] = df_stats.groupby(group_col)[col].diff()
        else:
            # 全局统计特征
            for col in vital_cols:
                if col in df_stats.columns:
                    # 基础统计量
                    df_stats[f'{col}_zscore'] = stats.zscore(df_stats[col])
                    df_stats[f'{col}_percentile'] = df_stats[col].rank(pct=True)
                    
                    # 异常值检测
                    Q1 = df_stats[col].quantile(0.25)
                    Q3 = df_stats[col].quantile(0.75)
                    IQR = Q3 - Q1
                    df_stats[f'{col}_is_outlier'] = (
                        (df_stats[col] < Q1 - 1.5 * IQR) | 
                        (df_stats[col] > Q3 + 1.5 * IQR)
                    ).astype(int)
        
        logger.info("✅ 统计特征创建完成")
        return df_stats
    
    def encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        编码分类特征
        
        Args:
            df: 输入数据框
            
        Returns:
            编码后的数据框
        """
        df_encoded = df.copy()
        logger.info("🏷️ 开始编码分类特征...")
        
        # 识别分类列
        categorical_cols = df_encoded.select_dtypes(include=['object', 'category']).columns
        
        for col in categorical_cols:
            if df_encoded[col].nunique() <= 10:  # 低基数分类变量
                # One-hot编码
                dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=True)
                df_encoded = pd.concat([df_encoded, dummies], axis=1)
                df_encoded.drop(col, axis=1, inplace=True)
                logger.info(f"  One-hot编码: {col} → {len(dummies.columns)} 列")
            else:  # 高基数分类变量
                # 标签编码
                if col not in self.encoders:
                    self.encoders[col] = LabelEncoder()
                df_encoded[f'{col}_encoded'] = self.encoders[col].fit_transform(df_encoded[col].astype(str))
                df_encoded.drop(col, axis=1, inplace=True)
                logger.info(f"  标签编码: {col}")
        
        logger.info("✅ 分类特征编码完成")
        return df_encoded
    
    def scale_features(self, df: pd.DataFrame, method: str = 'standard', 
                      fit: bool = True) -> pd.DataFrame:
        """
        特征缩放
        
        Args:
            df: 输入数据框
            method: 缩放方法 ('standard', 'minmax')
            fit: 是否拟合缩放器
            
        Returns:
            缩放后的数据框
        """
        df_scaled = df.copy()
        logger.info(f"⚖️ 开始特征缩放，方法: {method}")
        
        # 选择数值列
        numeric_cols = df_scaled.select_dtypes(include=[np.number]).columns
        
        if method in self.scalers:
            scaler = self.scalers[method]
            
            if fit:
                df_scaled[numeric_cols] = scaler.fit_transform(df_scaled[numeric_cols])
            else:
                df_scaled[numeric_cols] = scaler.transform(df_scaled[numeric_cols])
        
        logger.info("✅ 特征缩放完成")
        return df_scaled
    
    def select_features(self, df: pd.DataFrame, target_col: str, k: int = 20, 
                       method: str = 'f_score') -> Tuple[pd.DataFrame, List[str]]:
        """
        特征选择
        
        Args:
            df: 输入数据框
            target_col: 目标列名
            k: 选择的特征数量
            method: 选择方法
            
        Returns:
            选择后的数据框和特征名列表
        """
        logger.info(f"🎯 开始特征选择，方法: {method}，选择 {k} 个特征")
        
        # 准备特征和目标
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # 只保留数值特征
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_cols]
        
        # 选择特征选择方法
        if method == 'f_score':
            if y.dtype in ['object', 'category'] or y.nunique() < 10:
                selector = SelectKBest(score_func=f_classif, k=min(k, len(numeric_cols)))
            else:
                selector = SelectKBest(score_func=f_regression, k=min(k, len(numeric_cols)))
        elif method == 'mutual_info':
            selector = SelectKBest(score_func=mutual_info_classif, k=min(k, len(numeric_cols)))
        else:
            raise ValueError(f"不支持的特征选择方法: {method}")
        
        # 执行特征选择
        X_selected = selector.fit_transform(X_numeric, y)
        selected_features = numeric_cols[selector.get_support()].tolist()
        
        # 创建结果数据框
        df_selected = pd.DataFrame(X_selected, columns=selected_features, index=df.index)
        df_selected[target_col] = y
        
        logger.info(f"✅ 特征选择完成，选择了 {len(selected_features)} 个特征")
        logger.info(f"📋 选择的特征: {selected_features}")
        
        return df_selected, selected_features
    
    def reduce_dimensions(self, df: pd.DataFrame, n_components: int = 10, 
                         method: str = 'pca') -> Tuple[pd.DataFrame, object]:
        """
        维度减少
        
        Args:
            df: 输入数据框
            n_components: 降维后的维度数
            method: 降维方法
            
        Returns:
            降维后的数据框和降维器对象
        """
        logger.info(f"📉 开始维度减少，方法: {method}，目标维度: {n_components}")
        
        # 选择数值特征
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        X = df[numeric_cols]
        
        if method == 'pca':
            reducer = PCA(n_components=min(n_components, X.shape[1]))
            X_reduced = reducer.fit_transform(X)
            
            # 创建结果数据框
            component_names = [f'PC{i+1}' for i in range(X_reduced.shape[1])]
            df_reduced = pd.DataFrame(X_reduced, columns=component_names, index=df.index)
            
            # 解释方差比例
            explained_variance = reducer.explained_variance_ratio_
            cumulative_variance = np.cumsum(explained_variance)
            
            logger.info(f"✅ PCA完成，解释方差比例: {explained_variance[:5]}")
            logger.info(f"📊 累积解释方差: {cumulative_variance[:5]}")
        
        else:
            raise ValueError(f"不支持的降维方法: {method}")
        
        return df_reduced, reducer
    
    def generate_feature_report(self, df_original: pd.DataFrame, 
                              df_engineered: pd.DataFrame) -> Dict:
        """
        生成特征工程报告
        
        Args:
            df_original: 原始数据框
            df_engineered: 特征工程后的数据框
            
        Returns:
            特征工程报告
        """
        report = {
            'original_features': len(df_original.columns),
            'engineered_features': len(df_engineered.columns),
            'features_added': len(df_engineered.columns) - len(df_original.columns),
            'numeric_features': len(df_engineered.select_dtypes(include=[np.number]).columns),
            'categorical_features': len(df_engineered.select_dtypes(include=['object', 'category']).columns),
            'feature_types': df_engineered.dtypes.value_counts().to_dict(),
            'memory_usage': {
                'original_mb': df_original.memory_usage(deep=True).sum() / 1024 / 1024,
                'engineered_mb': df_engineered.memory_usage(deep=True).sum() / 1024 / 1024
            }
        }
        
        # 打印报告
        logger.info("📋 特征工程报告:")
        logger.info(f"  原始特征数: {report['original_features']}")
        logger.info(f"  工程后特征数: {report['engineered_features']}")
        logger.info(f"  新增特征数: {report['features_added']}")
        logger.info(f"  数值特征: {report['numeric_features']}")
        logger.info(f"  分类特征: {report['categorical_features']}")
        logger.info(f"  内存使用: {report['memory_usage']['original_mb']:.1f}MB → {report['memory_usage']['engineered_mb']:.1f}MB")
        
        return report

# 主处理函数
def engineer_health_features(df: pd.DataFrame, target_col: str = None) -> Tuple[pd.DataFrame, Dict]:
    """
    完整的健康数据特征工程流程
    
    Args:
        df: 输入数据框
        target_col: 目标列名
        
    Returns:
        特征工程后的数据框和报告
    """
    logger.info("🚀 开始完整特征工程流程...")
    
    engineer = MedicalFeatureEngineer()
    df_original = df.copy()
    
    # 1. 创建衍生特征
    df_processed = engineer.create_derived_features(df)
    
    # 2. 创建时间特征
    if 'timestamp' in df_processed.columns:
        df_processed = engineer.create_time_features(df_processed)
    
    # 3. 创建统计特征
    df_processed = engineer.create_statistical_features(df_processed)
    
    # 4. 编码分类特征
    df_processed = engineer.encode_categorical_features(df_processed)
    
    # 5. 特征缩放
    df_processed = engineer.scale_features(df_processed)
    
    # 6. 特征选择（如果有目标列）
    if target_col and target_col in df_processed.columns:
        df_processed, selected_features = engineer.select_features(df_processed, target_col)
    
    # 7. 生成报告
    report = engineer.generate_feature_report(df_original, df_processed)
    
    logger.info("✅ 特征工程流程完成！")
    
    return df_processed, report

# 命令行接口
def main():
    """主函数 - 命令行接口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="健康数据特征工程工具")
    parser.add_argument("--input-file", required=True, help="输入CSV文件")
    parser.add_argument("--output-file", help="输出CSV文件")
    parser.add_argument("--target-col", help="目标列名")
    
    args = parser.parse_args()
    
    # 读取数据
    df = pd.read_csv(args.input_file)
    
    # 执行特征工程
    df_engineered, report = engineer_health_features(df, args.target_col)
    
    # 保存结果
    if args.output_file:
        df_engineered.to_csv(args.output_file, index=False)
        logger.info(f"💾 结果保存到: {args.output_file}")

if __name__ == "__main__":
    main()