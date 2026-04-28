import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import matplotlib
import platform
import os

matplotlib.rcParams['axes.unicode_minus'] = False

system_name = platform.system()
if system_name == 'Windows':
    font_names = ['Microsoft YaHei', 'SimHei', 'SimSun', 'KaiTi', 'FangSong']
    for font_name in font_names:
        try:
            matplotlib.rcParams['font.sans-serif'] = [font_name] + matplotlib.rcParams['font.sans-serif']
            break
        except:
            continue
elif system_name == 'Darwin':
    try:
        matplotlib.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang SC'] + matplotlib.rcParams['font.sans-serif']
    except:
        pass
else:
    try:
        matplotlib.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Noto Sans CJK SC'] + matplotlib.rcParams['font.sans-serif']
    except:
        pass

matplotlib.rcParams['font.family'] = 'sans-serif'

try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False

from file_reader import read_file

COLOR_THEMES = {
    'default': {
        'figure_facecolor': 'white',
        'axes_facecolor': 'white',
        'axes_edgecolor': 'black',
        'grid_color': '#dddddd',
        'text_color': 'black',
        'line_color': '#1f77b4',
        'scatter_color': '#ff7f0e',
        'regression_color': '#d62728',
        'palette': 'coolwarm',
        'cmap': 'coolwarm'
    },
    'dark': {
        'figure_facecolor': '#1a1a2e',
        'axes_facecolor': '#16213e',
        'axes_edgecolor': '#0f3460',
        'grid_color': '#0f3460',
        'text_color': '#e94560',
        'line_color': '#e94560',
        'scatter_color': '#533483',
        'regression_color': '#e94560',
        'palette': 'magma',
        'cmap': 'magma'
    },
    'light_blue': {
        'figure_facecolor': '#f0f8ff',
        'axes_facecolor': '#ffffff',
        'axes_edgecolor': '#4682b4',
        'grid_color': '#b0c4de',
        'text_color': '#191970',
        'line_color': '#4682b4',
        'scatter_color': '#87ceeb',
        'regression_color': '#4169e1',
        'palette': 'Blues',
        'cmap': 'Blues'
    },
    'green': {
        'figure_facecolor': '#f0fff0',
        'axes_facecolor': '#ffffff',
        'axes_edgecolor': '#228b22',
        'grid_color': '#90ee90',
        'text_color': '#006400',
        'line_color': '#228b22',
        'scatter_color': '#98fb98',
        'regression_color': '#32cd32',
        'palette': 'Greens',
        'cmap': 'Greens'
    },
    'warm': {
        'figure_facecolor': '#fffaf0',
        'axes_facecolor': '#ffffff',
        'axes_edgecolor': '#d2691e',
        'grid_color': '#ffdab9',
        'text_color': '#8b4513',
        'line_color': '#d2691e',
        'scatter_color': '#ffa07a',
        'regression_color': '#ff6347',
        'palette': 'YlOrRd',
        'cmap': 'YlOrRd'
    },
    'professional': {
        'figure_facecolor': '#f8f9fa',
        'axes_facecolor': '#ffffff',
        'axes_edgecolor': '#343a40',
        'grid_color': '#e9ecef',
        'text_color': '#212529',
        'line_color': '#007bff',
        'scatter_color': '#6c757d',
        'regression_color': '#28a745',
        'palette': 'viridis',
        'cmap': 'viridis'
    }
}

LINE_STYLES = {
    'solid': '-',
    'dashed': '--',
    'dotted': ':',
    'dashdot': '-.'
}

MARKER_STYLES = {
    'circle': 'o',
    'square': 's',
    'triangle': '^',
    'diamond': 'D',
    'cross': 'x',
    'plus': '+',
    'star': '*'
}

FONT_STYLES = {
    'default': {'family': 'sans-serif', 'size': 10},
    'large': {'family': 'sans-serif', 'size': 12},
    'small': {'family': 'sans-serif', 'size': 8},
    'serif': {'family': 'serif', 'size': 10},
    'monospace': {'family': 'monospace', 'size': 10}
}

def apply_style_config(fig, ax, theme='default', show_grid=True, grid_style='--', 
                        font_style='default', title_size=14, label_size=10):
    """
    应用图表样式配置
    
    参数:
        fig: matplotlib Figure对象
        ax: matplotlib Axes对象
        theme: 颜色主题名称
        show_grid: 是否显示网格
        grid_style: 网格线条样式
        font_style: 字体样式
        title_size: 标题字体大小
        label_size: 标签字体大小
    """
    theme_colors = COLOR_THEMES.get(theme, COLOR_THEMES['default'])
    font_config = FONT_STYLES.get(font_style, FONT_STYLES['default'])
    
    fig.set_facecolor(theme_colors['figure_facecolor'])
    ax.set_facecolor(theme_colors['axes_facecolor'])
    
    ax.spines['top'].set_color(theme_colors['axes_edgecolor'])
    ax.spines['bottom'].set_color(theme_colors['axes_edgecolor'])
    ax.spines['left'].set_color(theme_colors['axes_edgecolor'])
    ax.spines['right'].set_color(theme_colors['axes_edgecolor'])
    
    ax.tick_params(axis='x', colors=theme_colors['text_color'])
    ax.tick_params(axis='y', colors=theme_colors['text_color'])
    
    if show_grid:
        ax.grid(True, linestyle=LINE_STYLES.get(grid_style, '--'), 
                color=theme_colors['grid_color'], alpha=0.7)
    else:
        ax.grid(False)
    
    plt.rc('font', **font_config)
    
    return theme_colors

def create_regression_plot(df, xlabel, ylabel, theme='default', show_grid=True, 
                           grid_style='--', font_style='default', line_style='solid',
                           marker_style='circle', show_regression=True, title=None,
                           figsize=(10, 6)):
    """
    创建回归图，返回Figure对象供Tkinter嵌入
    
    参数:
        df: pandas DataFrame
        xlabel: X轴列名
        ylabel: Y轴列名
        theme: 颜色主题
        show_grid: 是否显示网格
        grid_style: 网格线条样式
        font_style: 字体样式
        line_style: 线条样式
        marker_style: 散点标记样式
        show_regression: 是否显示回归线
        title: 图表标题
        figsize: 图表尺寸
    
    返回:
        matplotlib Figure对象
    """
    theme_colors = COLOR_THEMES.get(theme, COLOR_THEMES['default'])
    
    fig, ax = plt.subplots(figsize=figsize)
    
    apply_style_config(fig, ax, theme=theme, show_grid=show_grid, 
                       grid_style=grid_style, font_style=font_style)
    
    xdata = df[xlabel].dropna()
    ydata = df[ylabel].dropna()
    
    common_index = xdata.index.intersection(ydata.index)
    xdata = xdata.loc[common_index]
    ydata = ydata.loc[common_index]
    
    marker = MARKER_STYLES.get(marker_style, 'o')
    ax.scatter(xdata, ydata, color=theme_colors['scatter_color'], 
               marker=marker, alpha=0.7, label='数据点')
    
    if show_regression:
        z = np.polyfit(xdata, ydata, 1)
        p = np.poly1d(z)
        
        x_sorted = np.sort(xdata)
        ax.plot(x_sorted, p(x_sorted), 
                linestyle=LINE_STYLES.get(line_style, '-'),
                color=theme_colors['regression_color'],
                linewidth=2, label='回归线')
        
        corr = np.corrcoef(xdata, ydata)[0, 1]
        ax.text(0.05, 0.95, f'R = {corr:.4f}', transform=ax.transAxes,
                bbox=dict(facecolor='white', alpha=0.8),
                verticalalignment='top')
    
    ax.set_xlabel(xlabel, color=theme_colors['text_color'], fontsize=11, labelpad=10)
    ax.set_ylabel(ylabel, color=theme_colors['text_color'], fontsize=11, labelpad=10)
    
    if title:
        ax.set_title(title, color=theme_colors['text_color'], fontsize=14, fontweight='bold', pad=15)
    else:
        ax.set_title(f'{xlabel} 与 {ylabel} 回归分析', 
                    color=theme_colors['text_color'], fontsize=14, fontweight='bold', pad=15)
    
    ax.legend(loc='best', framealpha=0.8)
    plt.tight_layout()
    
    return fig

def create_scatter_plot(df, xlabel, ylabel, theme='default', show_grid=True,
                        grid_style='--', font_style='default', marker_style='circle',
                        title=None, figsize=(10, 6)):
    """
    创建散点图，返回Figure对象
    """
    theme_colors = COLOR_THEMES.get(theme, COLOR_THEMES['default'])
    
    fig, ax = plt.subplots(figsize=figsize)
    
    apply_style_config(fig, ax, theme=theme, show_grid=show_grid,
                       grid_style=grid_style, font_style=font_style)
    
    xdata = df[xlabel].dropna()
    ydata = df[ylabel].dropna()
    
    common_index = xdata.index.intersection(ydata.index)
    xdata = xdata.loc[common_index]
    ydata = ydata.loc[common_index]
    
    marker = MARKER_STYLES.get(marker_style, 'o')
    ax.scatter(xdata, ydata, color=theme_colors['scatter_color'], 
               marker=marker, alpha=0.7)
    
    ax.set_xlabel(xlabel, color=theme_colors['text_color'], fontsize=11, labelpad=10)
    ax.set_ylabel(ylabel, color=theme_colors['text_color'], fontsize=11, labelpad=10)
    
    if title:
        ax.set_title(title, color=theme_colors['text_color'], fontsize=14, fontweight='bold', pad=15)
    else:
        ax.set_title(f'{xlabel} 与 {ylabel} 散点图', 
                    color=theme_colors['text_color'], fontsize=14, fontweight='bold', pad=15)
    
    plt.tight_layout()
    
    return fig

def create_line_plot(df, xlabel, ylabel, theme='default', show_grid=True,
                     grid_style='--', font_style='default', line_style='solid',
                     title=None, figsize=(10, 6), sort_by_x=True):
    """
    创建折线图，返回Figure对象
    """
    theme_colors = COLOR_THEMES.get(theme, COLOR_THEMES['default'])
    
    fig, ax = plt.subplots(figsize=figsize)
    
    apply_style_config(fig, ax, theme=theme, show_grid=show_grid,
                       grid_style=grid_style, font_style=font_style)
    
    xdata = df[xlabel].dropna()
    ydata = df[ylabel].dropna()
    
    common_index = xdata.index.intersection(ydata.index)
    xdata = xdata.loc[common_index]
    ydata = ydata.loc[common_index]
    
    if sort_by_x:
        sort_idx = xdata.argsort()
        xdata = xdata.iloc[sort_idx]
        ydata = ydata.iloc[sort_idx]
    
    ax.plot(xdata, ydata, linestyle=LINE_STYLES.get(line_style, '-'),
            color=theme_colors['line_color'], linewidth=2, marker='o',
            markerfacecolor=theme_colors['scatter_color'])
    
    ax.set_xlabel(xlabel, color=theme_colors['text_color'], fontsize=11, labelpad=10)
    ax.set_ylabel(ylabel, color=theme_colors['text_color'], fontsize=11, labelpad=10)
    
    if title:
        ax.set_title(title, color=theme_colors['text_color'], fontsize=14, fontweight='bold', pad=15)
    else:
        ax.set_title(f'{xlabel} 趋势图', 
                    color=theme_colors['text_color'], fontsize=14, fontweight='bold', pad=15)
    
    plt.tight_layout()
    
    return fig

def create_histogram_plot(df, column_label, theme='default', show_grid=True,
                          grid_style='--', font_style='default', bins='auto',
                          title=None, figsize=(10, 6)):
    """
    创建直方图，返回Figure对象
    """
    theme_colors = COLOR_THEMES.get(theme, COLOR_THEMES['default'])
    
    fig, ax = plt.subplots(figsize=figsize)
    
    apply_style_config(fig, ax, theme=theme, show_grid=show_grid,
                       grid_style=grid_style, font_style=font_style)
    
    data = df[column_label].dropna()
    
    n, bins, patches = ax.hist(data, bins=bins, color=theme_colors['scatter_color'], 
                                alpha=0.7, edgecolor=theme_colors['axes_edgecolor'])
    
    ax.set_xlabel(column_label, color=theme_colors['text_color'], fontsize=11, labelpad=10)
    ax.set_ylabel('频数', color=theme_colors['text_color'], fontsize=11, labelpad=10)
    
    if title:
        ax.set_title(title, color=theme_colors['text_color'], fontsize=14, fontweight='bold', pad=15)
    else:
        ax.set_title(f'{column_label} 直方图', 
                    color=theme_colors['text_color'], fontsize=14, fontweight='bold', pad=15)
    
    plt.tight_layout()
    
    return fig

def create_box_plot(df, column_label, theme='default', show_grid=True,
                    grid_style='--', font_style='default', title=None, figsize=(12, 7)):
    """
    创建箱线图，返回Figure对象
    """
    theme_colors = COLOR_THEMES.get(theme, COLOR_THEMES['default'])
    
    fig, ax = plt.subplots(figsize=figsize)
    
    apply_style_config(fig, ax, theme=theme, show_grid=show_grid,
                       grid_style=grid_style, font_style=font_style)
    
    data = df[column_label].dropna()
    
    boxplot = ax.boxplot(data, patch_artist=True, vert=True)
    
    for patch in boxplot['boxes']:
        patch.set_facecolor(theme_colors['scatter_color'])
        patch.set_alpha(0.7)
    
    for element in ['whiskers', 'caps', 'medians', 'fliers']:
        plt.setp(boxplot[element], color=theme_colors['line_color'])
    
    ax.set_ylabel(column_label, color=theme_colors['text_color'], fontsize=11, labelpad=10)
    ax.set_xticklabels([column_label])
    
    if title:
        ax.set_title(title, color=theme_colors['text_color'], fontsize=14, fontweight='bold', pad=15)
    else:
        ax.set_title(f'{column_label} 箱线图', 
                    color=theme_colors['text_color'], fontsize=14, fontweight='bold', pad=15)
    
    stats_text = f'样本数: {len(data)}\n'
    stats_text += f'中位数: {np.median(data):.4f}\n'
    stats_text += f'均值: {np.mean(data):.4f}\n'
    
    q1 = np.percentile(data, 25)
    q3 = np.percentile(data, 75)
    iqr = q3 - q1
    stats_text += f'Q1: {q1:.4f}, Q3: {q3:.4f}\n'
    stats_text += f'IQR: {iqr:.4f}'
    
    plt.subplots_adjust(right=0.78)
    
    ax.text(1.03, 0.5, stats_text, transform=ax.transAxes,
            bbox=dict(facecolor='white', alpha=0.9, edgecolor=theme_colors['axes_edgecolor'], pad=10),
            verticalalignment='center', fontsize=10)
    
    plt.tight_layout(rect=[0, 0, 0.78, 1])
    
    return fig

def create_correlation_heatmap(df, theme='default', show_grid=False,
                                font_style='default', title=None, figsize=None):
    """
    创建相关性热力图，返回Figure对象
    """
    theme_colors = COLOR_THEMES.get(theme, COLOR_THEMES['default'])
    
    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr()
    
    num_cols = len(corr_matrix.columns)
    if figsize is None:
        figsize = (max(8, num_cols + 2), max(6, num_cols + 1))
    
    fig, ax = plt.subplots(figsize=figsize)
    
    cmap_name = theme_colors.get('cmap', 'coolwarm')
    
    if SEABORN_AVAILABLE:
        try:
            sns.heatmap(corr_matrix, annot=True, cmap=cmap_name,
                        center=0, square=True, linewidths=0.5,
                        cbar_kws={'shrink': 0.8, 'pad': 0.02}, ax=ax,
                        annot_kws={'size': 10},
                        fmt='.2f')
        except Exception as e:
            print(f"Seaborn heatmap error: {e}, using fallback")
            im = ax.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
            plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
            
            ax.set_xticks(np.arange(len(corr_matrix.columns)))
            ax.set_yticks(np.arange(len(corr_matrix.columns)))
            ax.set_xticklabels(corr_matrix.columns)
            ax.set_yticklabels(corr_matrix.columns)
            
            for i in range(len(corr_matrix.columns)):
                for j in range(len(corr_matrix.columns)):
                    val = corr_matrix.iloc[i, j]
                    text_color = 'white' if abs(val) > 0.5 else 'black'
                    ax.text(j, i, f'{val:.2f}',
                           ha='center', va='center', color=text_color, fontsize=10)
    else:
        im = ax.imshow(corr_matrix, cmap=cmap_name if cmap_name != 'coolwarm' else 'coolwarm', 
                       vmin=-1, vmax=1)
        plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        
        ax.set_xticks(np.arange(len(corr_matrix.columns)))
        ax.set_yticks(np.arange(len(corr_matrix.columns)))
        ax.set_xticklabels(corr_matrix.columns)
        ax.set_yticklabels(corr_matrix.columns)
        
        for i in range(len(corr_matrix.columns)):
            for j in range(len(corr_matrix.columns)):
                val = corr_matrix.iloc[i, j]
                text_color = 'white' if abs(val) > 0.5 else 'black'
                ax.text(j, i, f'{val:.2f}',
                       ha='center', va='center', color=text_color, fontsize=10)
    
    ax.set_facecolor(theme_colors['axes_facecolor'])
    fig.set_facecolor(theme_colors['figure_facecolor'])
    
    if title:
        ax.set_title(title, color=theme_colors['text_color'], fontsize=14, fontweight='bold', pad=20)
    else:
        ax.set_title('相关性热力图', 
                    color=theme_colors['text_color'], fontsize=14, fontweight='bold', pad=20)
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    plt.setp(ax.get_yticklabels(), rotation=0)
    
    plt.tight_layout()
    
    return fig

def get_available_themes():
    """返回可用的颜色主题列表"""
    return list(COLOR_THEMES.keys())

def get_available_line_styles():
    """返回可用的线条样式列表"""
    return list(LINE_STYLES.keys())

def get_available_marker_styles():
    """返回可用的标记样式列表"""
    return list(MARKER_STYLES.keys())

def get_available_font_styles():
    """返回可用的字体样式列表"""
    return list(FONT_STYLES.keys())

PLOT_CREATORS = {
    'regression': create_regression_plot,
    'scatter': create_scatter_plot,
    'line': create_line_plot,
    'histogram': create_histogram_plot,
    'box': create_box_plot,
    'heatmap': create_correlation_heatmap
}

if __name__ == '__main__':
    print("plotdata.py 已更新，支持中文字体和返回Figure对象")
