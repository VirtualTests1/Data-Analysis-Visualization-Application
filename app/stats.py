import pandas as pd
import numpy as np
from scipy import stats
from file_reader import read_file

def stats_columns(filename, xlabel, ylabel):
    df = read_file(filename)

    xdata = df[xlabel]
    ydata = df[ylabel]

    xstats = xdata.describe()
    ystats = ydata.describe()
    
    return xstats, ystats

def advanced_stats(filename, column_label):
    """
    计算高级统计指标：方差、四分位数、峰度、偏度等
    
    参数:
        filename: 文件路径
        column_label: 列名
    
    返回:
        包含所有统计指标的字典
    """
    df = read_file(filename)
    data = df[column_label].dropna()
    
    stats_dict = {}
    
    stats_dict['count'] = data.count()
    stats_dict['mean'] = data.mean()
    stats_dict['std'] = data.std()
    stats_dict['var'] = data.var()
    stats_dict['min'] = data.min()
    stats_dict['max'] = data.max()
    
    stats_dict['q25'] = data.quantile(0.25)
    stats_dict['q50'] = data.quantile(0.50)
    stats_dict['q75'] = data.quantile(0.75)
    stats_dict['iqr'] = stats_dict['q75'] - stats_dict['q25']
    
    stats_dict['skewness'] = data.skew()
    stats_dict['kurtosis'] = data.kurtosis()
    
    stats_dict['mode'] = data.mode().tolist() if len(data.mode()) > 0 else [np.nan]
    stats_dict['median'] = data.median()
    
    return stats_dict

def correlation_stats(filename, xlabel, ylabel):
    """
    计算两列数据的相关系数
    
    参数:
        filename: 文件路径
        xlabel: X轴列名
        ylabel: Y轴列名
    
    返回:
        包含相关系数和p值的字典
    """
    df = read_file(filename)
    xdata = df[xlabel].dropna()
    ydata = df[ylabel].dropna()
    
    common_index = xdata.index.intersection(ydata.index)
    xdata = xdata.loc[common_index]
    ydata = ydata.loc[common_index]
    
    corr_dict = {}
    
    pearson_corr, pearson_p = stats.pearsonr(xdata, ydata)
    corr_dict['pearson_correlation'] = pearson_corr
    corr_dict['pearson_p_value'] = pearson_p
    
    spearman_corr, spearman_p = stats.spearmanr(xdata, ydata)
    corr_dict['spearman_correlation'] = spearman_corr
    corr_dict['spearman_p_value'] = spearman_p
    
    corr_dict['covariance'] = np.cov(xdata, ydata)[0, 1]
    
    return corr_dict

def format_stats_for_display(stats_dict, column_name):
    """
    格式化统计指标用于显示
    
    参数:
        stats_dict: 统计指标字典
        column_name: 列名
    
    返回:
        格式化的字符串
    """
    lines = [f"=== {column_name} 统计指标 ==="]
    lines.append(f"样本数量: {stats_dict['count']}")
    lines.append(f"均值: {stats_dict['mean']:.4f}")
    lines.append(f"中位数: {stats_dict['median']:.4f}")
    lines.append(f"众数: {stats_dict['mode']}")
    lines.append(f"标准差: {stats_dict['std']:.4f}")
    lines.append(f"方差: {stats_dict['var']:.4f}")
    lines.append(f"最小值: {stats_dict['min']:.4f}")
    lines.append(f"最大值: {stats_dict['max']:.4f}")
    lines.append(f"")
    lines.append(f"=== 四分位数 ===")
    lines.append(f"25%分位数: {stats_dict['q25']:.4f}")
    lines.append(f"50%分位数(中位数): {stats_dict['q50']:.4f}")
    lines.append(f"75%分位数: {stats_dict['q75']:.4f}")
    lines.append(f"四分位距(IQR): {stats_dict['iqr']:.4f}")
    lines.append(f"")
    lines.append(f"=== 分布形态 ===")
    lines.append(f"偏度: {stats_dict['skewness']:.4f}")
    lines.append(f"峰度: {stats_dict['kurtosis']:.4f}")
    
    return "\n".join(lines)

def format_correlation_for_display(corr_dict, xlabel, ylabel):
    """
    格式化相关系数用于显示
    
    参数:
        corr_dict: 相关系数字典
        xlabel: X轴列名
        ylabel: Y轴列名
    
    返回:
        格式化的字符串
    """
    lines = [f"=== {xlabel} 与 {ylabel} 相关性分析 ==="]
    lines.append(f"")
    lines.append(f"皮尔逊相关系数: {corr_dict['pearson_correlation']:.4f}")
    lines.append(f"皮尔逊p值: {corr_dict['pearson_p_value']:.6f}")
    lines.append(f"")
    lines.append(f"斯皮尔曼相关系数: {corr_dict['spearman_correlation']:.4f}")
    lines.append(f"斯皮尔曼p值: {corr_dict['spearman_p_value']:.6f}")
    lines.append(f"")
    lines.append(f"协方差: {corr_dict['covariance']:.4f}")
    lines.append(f"")
    
    corr = corr_dict['pearson_correlation']
    if abs(corr) >= 0.8:
        strength = "强相关"
    elif abs(corr) >= 0.5:
        strength = "中等相关"
    elif abs(corr) >= 0.3:
        strength = "弱相关"
    else:
        strength = "几乎无相关"
    
    direction = "正相关" if corr > 0 else "负相关"
    
    lines.append(f"相关性强度: {strength}")
    lines.append(f"相关性方向: {direction}")
    
    return "\n".join(lines)

if __name__ == '__main__':
    print (stats_columns('tempRainYearly.csv','Temp', 'Rain' ))
