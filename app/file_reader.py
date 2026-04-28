import pandas as pd
import os

def read_file(filename, **kwargs):
    """
    通用文件读取函数，支持CSV、Excel(xlsx)、TXT、JSON格式
    
    参数:
        filename: 文件路径
        **kwargs: 传递给pandas读取函数的额外参数
    
    返回:
        pandas DataFrame
    """
    if not os.path.exists(filename):
        raise FileNotFoundError(f"文件不存在: {filename}")
    
    ext = os.path.splitext(filename)[1].lower()
    
    if ext == '.csv':
        return pd.read_csv(filename, **kwargs)
    
    elif ext in ['.xlsx', '.xls']:
        return pd.read_excel(filename, **kwargs)
    
    elif ext == '.txt':
        return pd.read_csv(filename, sep=None, engine='python', **kwargs)
    
    elif ext == '.json':
        return pd.read_json(filename, **kwargs)
    
    else:
        raise ValueError(f"不支持的文件格式: {ext}")

def get_file_extension(filename):
    """获取文件扩展名"""
    return os.path.splitext(filename)[1].lower()

def get_supported_formats():
    """返回支持的文件格式列表"""
    return ['.csv', '.xlsx', '.xls', '.txt', '.json']
