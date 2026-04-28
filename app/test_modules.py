#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
模块功能测试脚本
"""

import os
import sys
import pandas as pd
import numpy as np
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_file_reader():
    """测试文件读取模块"""
    print("=" * 50)
    print("测试文件读取模块...")
    print("=" * 50)
    
    from file_reader import read_file, get_supported_formats
    
    test_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'tempRainYearly.csv')
    
    if os.path.exists(test_file):
        df = read_file(test_file)
        print("[OK] 成功读取CSV文件")
        print(f"  行数: {len(df)}")
        print(f"  列数: {len(df.columns)}")
        print(f"  列名: {list(df.columns)}")
    else:
        print("[ERROR] 测试文件不存在: {test_file}")
    
    print(f"支持的格式: {get_supported_formats()}")
    print("[OK] 文件读取模块测试完成\n")

def test_stats():
    """测试统计模块"""
    print("=" * 50)
    print("测试统计模块...")
    print("=" * 50)
    
    from stats import advanced_stats, correlation_stats, format_stats_for_display, format_correlation_for_display
    
    test_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'tempRainYearly.csv')
    
    if os.path.exists(test_file):
        stats_dict = advanced_stats(test_file, 'Temp')
        print("[OK] 高级统计计算成功")
        print(f"  样本数量: {stats_dict['count']}")
        print(f"  均值: {stats_dict['mean']:.4f}")
        print(f"  方差: {stats_dict['var']:.4f}")
        print(f"  偏度: {stats_dict['skewness']:.4f}")
        print(f"  峰度: {stats_dict['kurtosis']:.4f}")
        print(f"  Q25: {stats_dict['q25']:.4f}, Q50: {stats_dict['q50']:.4f}, Q75: {stats_dict['q75']:.4f}")
        
        corr_dict = correlation_stats(test_file, 'Temp', 'Rain')
        print(f"\n[OK] 相关性分析成功")
        print(f"  皮尔逊相关系数: {corr_dict['pearson_correlation']:.4f}")
        print(f"  斯皮尔曼相关系数: {corr_dict['spearman_correlation']:.4f}")
        print(f"  协方差: {corr_dict['covariance']:.4f}")
        
        formatted_stats = format_stats_for_display(stats_dict, 'Temp')
        print(f"\n[OK] 格式化统计显示成功")
        print("  格式化输出预览:")
        print(formatted_stats[:200] + "...")
        
    print("[OK] 统计模块测试完成\n")

def test_data_cleaning():
    """测试数据清洗模块"""
    print("=" * 50)
    print("测试数据清洗模块...")
    print("=" * 50)
    
    from data_cleaning import analyze_data_quality, handle_missing_values, remove_duplicates, handle_outliers
    
    test_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'tempRainYearly.csv')
    
    if os.path.exists(test_file):
        quality_report, df = analyze_data_quality(test_file)
        print("[OK] 数据质量分析成功")
        print(f"  总行数: {quality_report['total_rows']}")
        print(f"  总列数: {quality_report['total_columns']}")
        print(f"  缺失值总数: {quality_report['missing_values']['total_missing']}")
        print(f"  重复行数: {quality_report['duplicates']['count']}")
        
        test_df = pd.DataFrame({
            'A': [1, 2, np.nan, 4, 5, 2, np.nan, 100],
            'B': ['a', 'b', 'a', np.nan, 'c', 'b', 'd', 'e']
        })
        
        cleaned_df, report = handle_missing_values(test_df, strategy='mean')
        print(f"\n[OK] 缺失值处理测试成功")
        print(f"  原始缺失值: {test_df.isnull().sum().sum()}")
        print(f"  处理后缺失值: {cleaned_df.isnull().sum().sum()}")
        
        test_df_with_duplicates = pd.DataFrame({
            'A': [1, 2, 2, 3, 3, 3, 4],
            'B': ['a', 'b', 'b', 'c', 'c', 'c', 'd']
        })
        
        deduped_df, report = remove_duplicates(test_df_with_duplicates)
        print(f"\n[OK] 重复值处理测试成功")
        print(f"  原始行数: {len(test_df_with_duplicates)}")
        print(f"  去重后行数: {len(deduped_df)}")
        print(f"  删除行数: {report['duplicates_removed']}")
        
        test_df_with_outliers = pd.DataFrame({
            'A': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 100, -50]
        })
        
        cleaned_df, report = handle_outliers(test_df_with_outliers, method='iqr', action='remove')
        print(f"\n[OK] 异常值处理测试成功")
        print(f"  原始行数: {len(test_df_with_outliers)}")
        print(f"  处理后行数: {len(cleaned_df)}")
        print(f"  检测到异常值: {report['total_outliers']}")
        
    print("[OK] 数据清洗模块测试完成\n")

def test_group_stats():
    """测试分组统计模块"""
    print("=" * 50)
    print("测试分组统计模块...")
    print("=" * 50)
    
    from group_stats import group_by_stats
    
    test_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'tempRainYearly.csv')
    
    if os.path.exists(test_file):
        test_df = pd.DataFrame({
            'Category': ['A', 'A', 'B', 'B', 'A', 'B', 'A'],
            'Value1': [10, 20, 30, 40, 50, 60, 70],
            'Value2': [1, 2, 3, 4, 5, 6, 7]
        })
        
        temp_file = os.path.join(os.path.dirname(__file__), 'test_group.csv')
        test_df.to_csv(temp_file, index=False)
        
        result_flat, result, report = group_by_stats(
            temp_file, 
            group_by_column='Category',
            agg_functions=['mean', 'sum', 'count']
        )
        
        print("[OK] 分组统计成功")
        print(f"  分组列: {report['group_by_column']}")
        print(f"  分组数量: {report['group_count']}")
        print(f"  分组名称: {report['group_names']}")
        print(f"  聚合函数: {report['aggregation_functions']}")
        print(f"\n  结果预览:")
        print(result_flat.to_string())
        
        os.remove(temp_file)
        
    print("[OK] 分组统计模块测试完成\n")

def test_plotdata():
    """测试绘图模块"""
    print("=" * 50)
    print("测试绘图模块...")
    print("=" * 50)
    
    from plotdata import (
        get_available_themes, get_available_line_styles,
        get_available_marker_styles, get_available_font_styles
    )
    
    print("[OK] 绘图模块导入成功")
    print(f"  可用颜色主题: {get_available_themes()}")
    print(f"  可用线条样式: {get_available_line_styles()}")
    print(f"  可用标记样式: {get_available_marker_styles()}")
    print(f"  可用字体样式: {get_available_font_styles()}")
    
    print("[OK] 绘图模块测试完成\n")

def main():
    """主测试函数"""
    print("\n" + "=" * 60)
    print("开始模块功能测试")
    print("=" * 60 + "\n")
    
    try:
        test_file_reader()
        test_stats()
        test_data_cleaning()
        test_group_stats()
        test_plotdata()
        
        print("=" * 60)
        print("所有模块测试完成!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n[ERROR] 测试过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == '__main__':
    sys.exit(main())
