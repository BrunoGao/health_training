#!/usr/bin/env python3
"""
数据预处理模块 - 健康数据清洗、标准化和质量控制
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, List, Tuple, Optional, Union
import logging
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class HealthDataPreprocessor:
    """健康数据预处理器"""
    
    def __init__(self):
        """初始化预处理器，设置正常生理指标范围"""
        
        # 正常生理指标范围（基于医学标准）
        self.vital_ranges = {
            'heart_rate': (40, 200),           # 心率 (bpm)
            'systolic_bp': (70, 250),          # 收缩压 (mmHg)
            'diastolic_bp': (40, 150),         # 舒张压 (mmHg)
            'oxygen_saturation': (70, 100),    # 血氧饱和度 (%)
            'body_temperature': (35.0, 42.0),  # 体温 (°C)
            'respiratory_rate': (8, 40),       # 呼吸频率 (次/分)
            'glucose': (70, 400),              # 血糖 (mg/dL)
            'bmi': (10, 50),                   # BMI
            'age': (0, 120),                   # 年龄
            'weight': (30, 300),               # 体重 (kg)
            'height': (100, 250)               # 身高 (cm)
        }
        
        # 单位转换配置
        self.unit_conversions = {
            'glucose_mmol_to_mgdl': 18.018,    # mmol/L to mg/dL
            'weight_lb_to_kg': 0.453592,       # lb to kg
            'height_in_to_cm': 2.54,           # inch to cm
            'temp_f_to_c': lambda f: (f - 32) * 5/9  # Fahrenheit to Celsius
        }
        
        # 常见列名映射（处理不同数据集的列名变化）
        self.column_mappings = {
            'hr': 'heart_rate',
            'heartrate': 'heart_rate',
            'pulse': 'heart_rate',
            'bp_sys': 'systolic_bp',
            'bp_dia': 'diastolic_bp',
            'sbp': 'systolic_bp',
            'dbp': 'diastolic_bp',
            'spo2': 'oxygen_saturation',
            'o2sat': 'oxygen_saturation',
            'temp': 'body_temperature',
            'temperature': 'body_temperature',
            'resp_rate': 'respiratory_rate',
            'rr': 'respiratory_rate',
            'glucose_level': 'glucose',
            'blood_glucose': 'glucose'
        }
    
    def standardize_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        标准化列名
        
        Args:
            df: 输入数据框
            
        Returns:
            列名标准化后的数据框
        """
        df_std = df.copy()
        
        # 转换为小写并替换特殊字符
        df_std.columns = df_std.columns.str.lower().str.replace(' ', '_').str.replace('-', '_')
        
        # 应用列名映射
        df_std = df_std.rename(columns=self.column_mappings)
        
        logger.info(f"✅ 列名标准化完成: {list(df_std.columns)}")
        return df_std
    
    def clean_vital_signs(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        清洗生理指标数据
        
        Args:
            df: 输入数据框
            
        Returns:
            清洗后的数据框
        """
        df_clean = df.copy()
        initial_rows = len(df_clean)
        
        logger.info(f"🧹 开始清洗数据，初始行数: {initial_rows}")
        
        # 1. 移除明显异常值
        for vital, (min_val, max_val) in self.vital_ranges.items():
            if vital in df_clean.columns:
                before_count = len(df_clean)
                mask = (df_clean[vital] >= min_val) & (df_clean[vital] <= max_val)
                df_clean = df_clean[mask]
                removed_count = before_count - len(df_clean)
                
                if removed_count > 0:
                    logger.info(f"  {vital}: 移除 {removed_count} 个异常值 (范围: {min_val}-{max_val})")
        
        # 2. 统计学异常值检测 (Z-score > 3)
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        outliers_removed = 0
        
        for col in numeric_cols:
            if col in df_clean.columns and len(df_clean[col].dropna()) > 0:
                z_scores = np.abs(stats.zscore(df_clean[col].dropna()))
                if len(z_scores) > 0:
                    outlier_mask = z_scores < 3
                    valid_indices = df_clean[col].dropna().index[outlier_mask]
                    before_count = len(df_clean)
                    df_clean = df_clean.loc[df_clean.index.intersection(valid_indices)]
                    outliers_removed += before_count - len(df_clean)
        
        if outliers_removed > 0:
            logger.info(f"  统计学异常值: 移除 {outliers_removed} 个数据点")
        
        # 3. 数据类型验证和修正
        df_clean = self._fix_data_types(df_clean)
        
        final_rows = len(df_clean)
        removed_percentage = (initial_rows - final_rows) / initial_rows * 100
        
        logger.info(f"✅ 数据清洗完成: {final_rows} 行 (移除 {removed_percentage:.1f}%)")
        
        return df_clean
    
    def _fix_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """修正数据类型"""
        df_fixed = df.copy()
        
        # 确保生理指标为数值型
        vital_columns = [col for col in self.vital_ranges.keys() if col in df_fixed.columns]
        
        for col in vital_columns:
            try:
                df_fixed[col] = pd.to_numeric(df_fixed[col], errors='coerce')
            except Exception as e:
                logger.warning(f"⚠️ 无法转换 {col} 为数值型: {e}")
        
        return df_fixed
    
    def handle_missing_values(self, df: pd.DataFrame, strategy: str = 'smart') -> pd.DataFrame:
        """
        智能缺失值处理
        
        Args:
            df: 输入数据框
            strategy: 处理策略 ('smart', 'drop', 'median', 'mean')
            
        Returns:
            处理缺失值后的数据框
        """
        df_filled = df.copy()
        
        logger.info(f"🔧 开始处理缺失值，策略: {strategy}")
        
        # 记录缺失值情况
        missing_info = df_filled.isnull().sum()
        missing_cols = missing_info[missing_info > 0]
        
        if len(missing_cols) > 0:
            logger.info(f"📊 发现缺失值:")
            for col, count in missing_cols.items():
                percentage = count / len(df_filled) * 100
                logger.info(f"  {col}: {count} ({percentage:.1f}%)")
        
        if strategy == 'drop':
            df_filled = df_filled.dropna()
            
        elif strategy == 'smart':
            for col in df_filled.columns:
                if df_filled[col].isnull().sum() > 0:
                    if df_filled[col].dtype in ['float64', 'int64']:
                        # 数值型：根据分布选择填充方法
                        if col in self.vital_ranges:
                            # 生理指标用中位数
                            fill_value = df_filled[col].median()
                        else:
                            # 其他数值用均值
                            fill_value = df_filled[col].mean()
                        df_filled[col].fillna(fill_value, inplace=True)
                    else:
                        # 分类型：用众数
                        if len(df_filled[col].mode()) > 0:
                            fill_value = df_filled[col].mode()[0]
                            df_filled[col].fillna(fill_value, inplace=True)
        
        elif strategy == 'median':
            numeric_cols = df_filled.select_dtypes(include=[np.number]).columns
            df_filled[numeric_cols] = df_filled[numeric_cols].fillna(df_filled[numeric_cols].median())
            
        elif strategy == 'mean':
            numeric_cols = df_filled.select_dtypes(include=[np.number]).columns
            df_filled[numeric_cols] = df_filled[numeric_cols].fillna(df_filled[numeric_cols].mean())
        
        # 验证处理结果
        remaining_missing = df_filled.isnull().sum().sum()
        logger.info(f"✅ 缺失值处理完成，剩余缺失值: {remaining_missing}")
        
        return df_filled
    
    def standardize_units(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        单位标准化
        
        Args:
            df: 输入数据框
            
        Returns:
            单位标准化后的数据框
        """
        df_std = df.copy()
        
        logger.info("🔧 开始单位标准化...")
        
        # 血糖单位转换 (mmol/L → mg/dL)
        glucose_mmol_cols = [col for col in df_std.columns if 'glucose' in col.lower() and 'mmol' in col.lower()]
        for col in glucose_mmol_cols:
            new_col = col.replace('mmol', 'mg_dl')
            df_std[new_col] = df_std[col] * self.unit_conversions['glucose_mmol_to_mgdl']
            logger.info(f"  血糖转换: {col} → {new_col} (mmol/L → mg/dL)")
        
        # 体重单位转换 (lb → kg)
        weight_lb_cols = [col for col in df_std.columns if 'weight' in col.lower() and 'lb' in col.lower()]
        for col in weight_lb_cols:
            new_col = col.replace('lb', 'kg')
            df_std[new_col] = df_std[col] * self.unit_conversions['weight_lb_to_kg']
            logger.info(f"  体重转换: {col} → {new_col} (lb → kg)")
        
        # 身高单位转换 (inch → cm)
        height_in_cols = [col for col in df_std.columns if 'height' in col.lower() and ('in' in col.lower() or 'inch' in col.lower())]
        for col in height_in_cols:
            new_col = col.replace('in', 'cm').replace('inch', 'cm')
            df_std[new_col] = df_std[col] * self.unit_conversions['height_in_to_cm']
            logger.info(f"  身高转换: {col} → {new_col} (inch → cm)")
        
        # 体温单位转换 (Fahrenheit → Celsius)
        temp_f_cols = [col for col in df_std.columns if 'temp' in col.lower() and 'f' in col.lower()]
        for col in temp_f_cols:
            if df_std[col].max() > 50:  # 假设大于50的是华氏度
                new_col = col.replace('_f', '_c').replace('fahrenheit', 'celsius')
                df_std[new_col] = df_std[col].apply(self.unit_conversions['temp_f_to_c'])
                logger.info(f"  体温转换: {col} → {new_col} (°F → °C)")
        
        logger.info("✅ 单位标准化完成")
        return df_std
    
    def detect_and_fix_encoding_issues(self, df: pd.DataFrame) -> pd.DataFrame:
        """检测和修复编码问题"""
        df_fixed = df.copy()
        
        # 检查文本列的编码问题
        text_cols = df_fixed.select_dtypes(include=['object']).columns
        
        for col in text_cols:
            # 移除异常字符
            if df_fixed[col].dtype == 'object':
                df_fixed[col] = df_fixed[col].astype(str).str.encode('utf-8', errors='ignore').str.decode('utf-8')
        
        return df_fixed
    
    def normalize_time_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        标准化时间列
        
        Args:
            df: 输入数据框
            
        Returns:
            时间列标准化后的数据框
        """
        df_time = df.copy()
        
        # 识别可能的时间列
        time_columns = []
        for col in df_time.columns:
            if any(keyword in col.lower() for keyword in ['time', 'date', 'timestamp', 'created', 'updated']):
                time_columns.append(col)
        
        if time_columns:
            logger.info(f"🕐 发现时间列: {time_columns}")
            
            for col in time_columns:
                try:
                    df_time[col] = pd.to_datetime(df_time[col], infer_datetime_format=True)
                    logger.info(f"  ✅ {col} 时间格式标准化成功")
                except Exception as e:
                    logger.warning(f"  ⚠️ {col} 时间格式转换失败: {e}")
        
        return df_time
    
    def generate_quality_report(self, df_original: pd.DataFrame, df_processed: pd.DataFrame) -> Dict:
        """
        生成数据质量报告
        
        Args:
            df_original: 原始数据框
            df_processed: 处理后数据框
            
        Returns:
            质量报告字典
        """
        report = {
            'original_shape': df_original.shape,
            'processed_shape': df_processed.shape,
            'rows_removed': df_original.shape[0] - df_processed.shape[0],
            'removal_percentage': (df_original.shape[0] - df_processed.shape[0]) / df_original.shape[0] * 100,
            'columns_added': df_processed.shape[1] - df_original.shape[1],
            'missing_values_original': df_original.isnull().sum().sum(),
            'missing_values_processed': df_processed.isnull().sum().sum(),
            'numeric_columns': len(df_processed.select_dtypes(include=[np.number]).columns),
            'categorical_columns': len(df_processed.select_dtypes(include=['object']).columns),
            'data_types': df_processed.dtypes.to_dict()
        }
        
        # 打印报告
        logger.info("📋 数据质量报告:")
        logger.info(f"  原始数据: {report['original_shape']}")
        logger.info(f"  处理后数据: {report['processed_shape']}")
        logger.info(f"  移除行数: {report['rows_removed']} ({report['removal_percentage']:.1f}%)")
        logger.info(f"  新增列数: {report['columns_added']}")
        logger.info(f"  缺失值: {report['missing_values_original']} → {report['missing_values_processed']}")
        logger.info(f"  数值列: {report['numeric_columns']}, 分类列: {report['categorical_columns']}")
        
        return report
    
    def process_dataset(self, df: pd.DataFrame, dataset_name: str = "unknown") -> Tuple[pd.DataFrame, Dict]:
        """
        完整数据预处理流程
        
        Args:
            df: 输入数据框
            dataset_name: 数据集名称
            
        Returns:
            处理后的数据框和质量报告
        """
        logger.info(f"🚀 开始处理数据集: {dataset_name}")
        df_original = df.copy()
        
        # 1. 标准化列名
        df_processed = self.standardize_column_names(df)
        
        # 2. 修复编码问题
        df_processed = self.detect_and_fix_encoding_issues(df_processed)
        
        # 3. 标准化单位
        df_processed = self.standardize_units(df_processed)
        
        # 4. 标准化时间列
        df_processed = self.normalize_time_columns(df_processed)
        
        # 5. 清洗生理指标
        df_processed = self.clean_vital_signs(df_processed)
        
        # 6. 处理缺失值
        df_processed = self.handle_missing_values(df_processed, strategy='smart')
        
        # 7. 生成质量报告
        quality_report = self.generate_quality_report(df_original, df_processed)
        
        logger.info(f"✅ 数据集 {dataset_name} 预处理完成")
        
        return df_processed, quality_report

# 批处理函数
def process_multiple_datasets(data_dir: str, output_dir: str = None) -> Dict[str, Tuple[pd.DataFrame, Dict]]:
    """
    批量处理多个数据集
    
    Args:
        data_dir: 数据目录
        output_dir: 输出目录，None表示不保存
        
    Returns:
        处理结果字典
    """
    preprocessor = HealthDataPreprocessor()
    results = {}
    
    data_path = Path(data_dir)
    csv_files = list(data_path.glob("**/*.csv"))
    
    logger.info(f"🔍 发现 {len(csv_files)} 个CSV文件")
    
    for csv_file in csv_files:
        try:
            logger.info(f"\n📁 处理文件: {csv_file.name}")
            
            # 读取数据
            df = pd.read_csv(csv_file)
            
            # 处理数据
            df_processed, quality_report = preprocessor.process_dataset(df, csv_file.stem)
            
            # 保存结果
            if output_dir:
                output_path = Path(output_dir)
                output_path.mkdir(exist_ok=True)
                output_file = output_path / f"{csv_file.stem}_processed.csv"
                df_processed.to_csv(output_file, index=False)
                logger.info(f"💾 保存到: {output_file}")
            
            results[csv_file.stem] = (df_processed, quality_report)
            
        except Exception as e:
            logger.error(f"❌ 处理文件 {csv_file.name} 失败: {e}")
            results[csv_file.stem] = (None, {'error': str(e)})
    
    logger.info(f"\n🎉 批量处理完成，成功处理 {sum(1 for r in results.values() if r[0] is not None)} 个文件")
    
    return results

# 命令行接口
def main():
    """主函数 - 命令行接口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="健康数据预处理工具")
    parser.add_argument("--input-dir", required=True, help="输入数据目录")
    parser.add_argument("--output-dir", help="输出目录（可选）")
    parser.add_argument("--file", help="处理单个文件")
    
    args = parser.parse_args()
    
    if args.file:
        # 处理单个文件
        preprocessor = HealthDataPreprocessor()
        df = pd.read_csv(args.file)
        df_processed, report = preprocessor.process_dataset(df, Path(args.file).stem)
        
        if args.output_dir:
            output_path = Path(args.output_dir)
            output_path.mkdir(exist_ok=True)
            output_file = output_path / f"{Path(args.file).stem}_processed.csv"
            df_processed.to_csv(output_file, index=False)
            print(f"结果保存到: {output_file}")
    else:
        # 批量处理
        results = process_multiple_datasets(args.input_dir, args.output_dir)

if __name__ == "__main__":
    main()