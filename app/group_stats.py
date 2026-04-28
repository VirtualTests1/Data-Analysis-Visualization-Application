import pandas as pd
import numpy as np
from file_reader import read_file

def group_by_stats(filename, group_by_column, agg_columns=None, agg_functions=None):
    """
    按指定列分组进行统计分析
    
    参数:
        filename: 文件路径
        group_by_column: 用于分组的列名
        agg_columns: 需要聚合的列名列表，None表示所有数值列
        agg_functions: 聚合函数列表，可选值: 'mean', 'sum', 'count', 'min', 'max', 
                       'median', 'std', 'var', 'first', 'last'
    
    返回:
        分组统计结果DataFrame和统计报告
    """
    df = read_file(filename)
    
    if group_by_column not in df.columns:
        raise ValueError(f"分组列 '{group_by_column}' 不存在于数据中")
    
    if agg_functions is None:
        agg_functions = ['mean', 'sum', 'count']
    
    valid_agg_funcs = ['mean', 'sum', 'count', 'min', 'max', 'median', 'std', 'var', 'first', 'last']
    agg_functions = [f for f in agg_functions if f in valid_agg_funcs]
    
    if agg_columns is None:
        agg_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        if group_by_column in agg_columns:
            agg_columns.remove(group_by_column)
    else:
        agg_columns = [col for col in agg_columns if col in df.columns and col != group_by_column]
    
    if not agg_columns:
        raise ValueError("没有可用于聚合的数值列")
    
    groupby_obj = df.groupby(group_by_column)
    
    agg_dict = {}
    for col in agg_columns:
        agg_dict[col] = agg_functions
    
    result = groupby_obj.agg(agg_dict)
    
    result_flat = result.copy()
    result_flat.columns = ['_'.join(col).strip() for col in result_flat.columns.values]
    result_flat = result_flat.reset_index()
    
    report = {
        'group_by_column': group_by_column,
        'aggregated_columns': agg_columns,
        'aggregation_functions': agg_functions,
        'group_count': len(result),
        'group_names': result.index.tolist()
    }
    
    return result_flat, result, report

def pivot_table_stats(filename, index_column, values_column, aggfunc='mean', columns=None):
    """
    创建数据透视表进行交叉分析
    
    参数:
        filename: 文件路径
        index_column: 行索引列名
        values_column: 值列名
        aggfunc: 聚合函数
        columns: 列分组列名(可选)
    
    返回:
        透视表DataFrame和报告
    """
    df = read_file(filename)
    
    pivot = pd.pivot_table(
        df,
        index=index_column,
        values=values_column,
        columns=columns,
        aggfunc=aggfunc,
        fill_value=0
    )
    
    report = {
        'index_column': index_column,
        'values_column': values_column,
        'columns': columns,
        'aggregation_function': aggfunc,
        'shape': pivot.shape
    }
    
    return pivot, report

def format_group_stats_for_display(result_flat, report):
    """
    格式化分组统计结果用于显示
    
    参数:
        result_flat: 扁平化的分组结果DataFrame
        report: 统计报告
    
    返回:
        格式化的字符串
    """
    lines = []
    lines.append("=" * 60)
    lines.append("分组统计报告")
    lines.append("=" * 60)
    lines.append(f"")
    lines.append(f"分组列: {report['group_by_column']}")
    lines.append(f"聚合列: {', '.join(report['aggregated_columns'])}")
    lines.append(f"聚合函数: {', '.join(report['aggregation_functions'])}")
    lines.append(f"分组数量: {report['group_count']}")
    lines.append(f"")
    
    lines.append("-" * 60)
    lines.append("分组详情:")
    lines.append("-" * 60)
    
    for idx, row in result_flat.iterrows():
        lines.append(f"")
        lines.append(f"组: {row[report['group_by_column']]}")
        for col in result_flat.columns:
            if col != report['group_by_column']:
                value = row[col]
                if isinstance(value, (int, float)):
                    lines.append(f"  {col}: {value:.4f}")
                else:
                    lines.append(f"  {col}: {value}")
    
    return "\n".join(lines)

def format_pivot_table_for_display(pivot, report):
    """
    格式化透视表用于显示
    
    参数:
        pivot: 透视表DataFrame
        report: 报告字典
    
    返回:
        格式化的字符串
    """
    lines = []
    lines.append("=" * 60)
    lines.append("数据透视表报告")
    lines.append("=" * 60)
    lines.append(f"")
    lines.append(f"行索引: {report['index_column']}")
    lines.append(f"值列: {report['values_column']}")
    lines.append(f"聚合函数: {report['aggregation_function']}")
    if report['columns']:
        lines.append(f"列分组: {report['columns']}")
    lines.append(f"")
    
    lines.append("-" * 60)
    lines.append("透视表内容:")
    lines.append("-" * 60)
    lines.append(f"")
    
    lines.append(pivot.to_string())
    
    return "\n".join(lines)
