import pandas as pd
import numpy as np
from file_reader import read_file
import os

def analyze_data_quality(filename):
    """
    分析数据质量，报告缺失值、重复值、异常值情况
    
    参数:
        filename: 文件路径
    
    返回:
        包含数据质量分析结果的字典
    """
    df = read_file(filename)
    
    quality_report = {}
    quality_report['total_rows'] = len(df)
    quality_report['total_columns'] = len(df.columns)
    
    missing_stats = df.isnull().sum()
    missing_percent = (df.isnull().sum() / len(df)) * 100
    quality_report['missing_values'] = {
        'by_column': missing_stats.to_dict(),
        'percent_by_column': missing_percent.to_dict(),
        'total_missing': int(missing_stats.sum()),
        'total_missing_percent': (missing_stats.sum() / (len(df) * len(df.columns))) * 100
    }
    
    duplicate_count = int(df.duplicated().sum())
    quality_report['duplicates'] = {
        'count': duplicate_count,
        'percent': (duplicate_count / len(df)) * 100
    }
    
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    outlier_report = {}
    
    for col in numeric_columns:
        data = df[col].dropna()
        if len(data) == 0:
            continue
        
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = ((data < lower_bound) | (data > upper_bound))
        outlier_count = int(outliers.sum())
        
        outlier_report[col] = {
            'count': outlier_count,
            'percent': (outlier_count / len(data)) * 100 if len(data) > 0 else 0,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'Q1': Q1,
            'Q3': Q3,
            'IQR': IQR
        }
    
    quality_report['outliers'] = outlier_report
    quality_report['numeric_columns'] = numeric_columns
    
    return quality_report, df

def handle_missing_values(df, strategy='drop', fill_value=None, columns=None):
    """
    处理缺失值
    
    参数:
        df: pandas DataFrame
        strategy: 处理策略
            - 'drop': 删除包含缺失值的行
            - 'drop_column': 删除包含缺失值的列
            - 'mean': 用均值填充(仅数值列)
            - 'median': 用中位数填充(仅数值列)
            - 'mode': 用众数填充
            - 'constant': 用常数填充
        fill_value: 常数填充时使用的值
        columns: 指定要处理的列名列表，None表示处理所有列
    
    返回:
        处理后的DataFrame和处理报告
    """
    report = {}
    original_shape = df.shape
    original_missing = int(df.isnull().sum().sum())
    
    if columns is None:
        columns = df.columns.tolist()
    else:
        columns = [col for col in columns if col in df.columns]
    
    df_cleaned = df.copy()
    
    if strategy == 'drop':
        df_cleaned = df_cleaned.dropna(subset=columns)
        report['action'] = '删除包含缺失值的行'
        
    elif strategy == 'drop_column':
        cols_to_drop = [col for col in columns if df[col].isnull().any()]
        df_cleaned = df_cleaned.drop(columns=cols_to_drop)
        report['action'] = f'删除包含缺失值的列: {cols_to_drop}'
        
    elif strategy == 'mean':
        numeric_cols = [col for col in columns if df[col].dtype in [np.number, 'int64', 'float64']]
        for col in numeric_cols:
            df_cleaned[col] = df_cleaned[col].fillna(df_cleaned[col].mean())
        report['action'] = f'用均值填充数值列: {numeric_cols}'
        
    elif strategy == 'median':
        numeric_cols = [col for col in columns if df[col].dtype in [np.number, 'int64', 'float64']]
        for col in numeric_cols:
            df_cleaned[col] = df_cleaned[col].fillna(df_cleaned[col].median())
        report['action'] = f'用中位数填充数值列: {numeric_cols}'
        
    elif strategy == 'mode':
        for col in columns:
            mode_val = df_cleaned[col].mode()
            if len(mode_val) > 0:
                df_cleaned[col] = df_cleaned[col].fillna(mode_val.iloc[0])
        report['action'] = '用众数填充缺失值'
        
    elif strategy == 'constant':
        if fill_value is not None:
            df_cleaned[columns] = df_cleaned[columns].fillna(fill_value)
            report['action'] = f'用常量 {fill_value} 填充缺失值'
        else:
            report['action'] = '未指定填充值，未执行填充'
    else:
        report['action'] = '未知策略，未执行任何操作'
        return df, report
    
    report['original_rows'] = original_shape[0]
    report['original_columns'] = original_shape[1]
    report['new_rows'] = df_cleaned.shape[0]
    report['new_columns'] = df_cleaned.shape[1]
    report['original_missing'] = original_missing
    report['new_missing'] = int(df_cleaned.isnull().sum().sum())
    report['removed_missing'] = original_missing - report['new_missing']
    
    return df_cleaned, report

def remove_duplicates(df, keep='first'):
    """
    删除重复值
    
    参数:
        df: pandas DataFrame
        keep: 保留策略
            - 'first': 保留第一个出现的
            - 'last': 保留最后一个出现的
            - False: 删除所有重复行
    
    返回:
        处理后的DataFrame和处理报告
    """
    report = {}
    original_shape = df.shape
    duplicate_count = int(df.duplicated().sum())
    
    df_cleaned = df.drop_duplicates(keep=keep)
    
    report['original_rows'] = original_shape[0]
    report['new_rows'] = df_cleaned.shape[0]
    report['duplicates_removed'] = original_shape[0] - df_cleaned.shape[0]
    report['keep_strategy'] = '保留第一个' if keep == 'first' else ('保留最后一个' if keep == 'last' else '删除所有')
    
    return df_cleaned, report

def handle_outliers(df, columns=None, method='iqr', action='remove', factor=1.5):
    """
    处理异常值
    
    参数:
        df: pandas DataFrame
        columns: 指定要处理的数值列名列表，None表示处理所有数值列
        method: 检测方法
            - 'iqr': 四分位距方法
            - 'zscore': Z-score方法
        action: 处理方式
            - 'remove': 删除异常值行
            - 'cap': 将异常值裁剪到边界值
            - 'mark': 标记异常值(新增列)
        factor: IQR因子(默认1.5)或Z-score阈值(默认3)
    
    返回:
        处理后的DataFrame和处理报告
    """
    report = {}
    original_shape = df.shape
    
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    else:
        columns = [col for col in columns if col in df.columns and df[col].dtype in [np.number, 'int64', 'float64']]
    
    df_cleaned = df.copy()
    outlier_indices = set()
    outlier_count_by_col = {}
    
    for col in columns:
        data = df_cleaned[col].dropna()
        if len(data) == 0:
            continue
        
        if method == 'iqr':
            Q1 = data.quantile(0.25)
            Q3 = data.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - factor * IQR
            upper_bound = Q3 + factor * IQR
            col_outliers = data[(data < lower_bound) | (data > upper_bound)].index
        else:
            from scipy import stats
            z_scores = np.abs(stats.zscore(data))
            col_outliers = data[z_scores > factor].index
            lower_bound = data.mean() - factor * data.std()
            upper_bound = data.mean() + factor * data.std()
        
        outlier_count_by_col[col] = len(col_outliers)
        outlier_indices.update(col_outliers.tolist())
        
        if action == 'cap':
            df_cleaned.loc[df_cleaned[col] < lower_bound, col] = lower_bound
            df_cleaned.loc[df_cleaned[col] > upper_bound, col] = upper_bound
        elif action == 'mark':
            df_cleaned[f'{col}_is_outlier'] = False
            df_cleaned.loc[col_outliers, f'{col}_is_outlier'] = True
    
    if action == 'remove':
        df_cleaned = df_cleaned.drop(index=list(outlier_indices))
    
    report['method'] = '四分位距(IQR)' if method == 'iqr' else 'Z-score'
    report['action'] = '删除' if action == 'remove' else ('裁剪' if action == 'cap' else '标记')
    report['columns_processed'] = columns
    report['outliers_by_column'] = outlier_count_by_col
    report['total_outliers'] = len(outlier_indices)
    report['original_rows'] = original_shape[0]
    report['new_rows'] = df_cleaned.shape[0]
    
    return df_cleaned, report

def clean_data_pipeline(filename, output_filename=None, 
                         missing_strategy='drop', missing_fill_value=None,
                         remove_duplicates_flag=True,
                         outlier_method='iqr', outlier_action='remove', outlier_factor=1.5):
    """
    一键数据清洗流水线
    
    参数:
        filename: 输入文件路径
        output_filename: 输出文件路径(可选)
        missing_strategy: 缺失值处理策略
        missing_fill_value: 缺失值填充值(仅constant策略)
        remove_duplicates_flag: 是否删除重复值
        outlier_method: 异常值检测方法
        outlier_action: 异常值处理方式
        outlier_factor: 异常值检测因子
    
    返回:
        清洗后的DataFrame和完整报告
    """
    quality_report, df = analyze_data_quality(filename)
    
    full_report = {
        'original_quality': quality_report,
        'steps': []
    }
    
    df_cleaned = df.copy()
    
    if quality_report['missing_values']['total_missing'] > 0:
        df_cleaned, step_report = handle_missing_values(
            df_cleaned, strategy=missing_strategy, fill_value=missing_fill_value
        )
        full_report['steps'].append({'type': 'missing_values', 'report': step_report})
    
    if remove_duplicates_flag and quality_report['duplicates']['count'] > 0:
        df_cleaned, step_report = remove_duplicates(df_cleaned)
        full_report['steps'].append({'type': 'duplicates', 'report': step_report})
    
    if quality_report['outliers']:
        total_outliers = sum(out['count'] for out in quality_report['outliers'].values())
        if total_outliers > 0:
            df_cleaned, step_report = handle_outliers(
                df_cleaned, method=outlier_method, action=outlier_action, factor=outlier_factor
            )
            full_report['steps'].append({'type': 'outliers', 'report': step_report})
    
    if output_filename:
        ext = os.path.splitext(output_filename)[1].lower()
        if ext == '.csv':
            df_cleaned.to_csv(output_filename, index=False)
        elif ext in ['.xlsx', '.xls']:
            df_cleaned.to_excel(output_filename, index=False)
        elif ext == '.json':
            df_cleaned.to_json(output_filename, orient='records')
        else:
            df_cleaned.to_csv(output_filename, index=False)
        full_report['output_file'] = output_filename
    
    full_report['summary'] = {
        'original_rows': len(df),
        'original_columns': len(df.columns),
        'cleaned_rows': len(df_cleaned),
        'cleaned_columns': len(df_cleaned.columns),
        'rows_removed': len(df) - len(df_cleaned),
        'columns_removed': len(df.columns) - len(df_cleaned.columns)
    }
    
    return df_cleaned, full_report

def format_quality_report_for_display(quality_report):
    """
    格式化数据质量报告用于显示
    
    参数:
        quality_report: 数据质量分析报告
    
    返回:
        格式化的字符串
    """
    lines = ["=== 数据质量分析报告 ==="]
    lines.append(f"")
    lines.append(f"总行数: {quality_report['total_rows']}")
    lines.append(f"总列数: {quality_report['total_columns']}")
    lines.append(f"")
    
    missing = quality_report['missing_values']
    lines.append(f"=== 缺失值分析 ===")
    lines.append(f"总缺失值数量: {missing['total_missing']}")
    lines.append(f"缺失值占比: {missing['total_missing_percent']:.2f}%")
    lines.append(f"各列缺失值:")
    for col, count in missing['by_column'].items():
        if count > 0:
            lines.append(f"  {col}: {count} ({missing['percent_by_column'][col]:.2f}%)")
    lines.append(f"")
    
    duplicates = quality_report['duplicates']
    lines.append(f"=== 重复值分析 ===")
    lines.append(f"重复行数量: {duplicates['count']}")
    lines.append(f"重复行占比: {duplicates['percent']:.2f}%")
    lines.append(f"")
    
    lines.append(f"=== 异常值分析 (IQR方法) ===")
    outliers = quality_report['outliers']
    if outliers:
        for col, info in outliers.items():
            if info['count'] > 0:
                lines.append(f"列 {col}:")
                lines.append(f"  异常值数量: {info['count']} ({info['percent']:.2f}%)")
                lines.append(f"  Q1: {info['Q1']:.4f}, Q3: {info['Q3']:.4f}, IQR: {info['IQR']:.4f}")
                lines.append(f"  正常范围: [{info['lower_bound']:.4f}, {info['upper_bound']:.4f}]")
    else:
        lines.append(f"未检测到数值列或无异常值")
    
    return "\n".join(lines)
