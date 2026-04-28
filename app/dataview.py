import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import os
import threading
import pandas as pd
import numpy as np

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import matplotlib
matplotlib.use('TkAgg')

from file_reader import read_file, get_supported_formats
from stats import (
    stats_columns, advanced_stats, correlation_stats,
    format_stats_for_display, format_correlation_for_display
)
from data_cleaning import (
    analyze_data_quality, handle_missing_values, remove_duplicates,
    handle_outliers, clean_data_pipeline, format_quality_report_for_display
)
from group_stats import (
    group_by_stats, pivot_table_stats, format_group_stats_for_display
)
from plotdata import (
    PLOT_CREATORS, get_available_themes, get_available_line_styles,
    get_available_marker_styles, get_available_font_styles
)

class DataAnalysisApp:
    def __init__(self, root):
        self.root = root
        self.root.title("数据分析可视化系统 v2.0")
        self.root.geometry("1400x900")
        self.root.minsize(1200, 800)
        
        self.current_file = None
        self.df = None
        self.cleaned_df = None
        
        self.current_figure = None
        self.current_canvas = None
        self.current_toolbar = None
        
        self.create_menu()
        self.create_main_layout()
        self.create_status_bar()
        
    def create_menu(self):
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="文件", menu=file_menu)
        file_menu.add_command(label="打开文件", command=self.open_file)
        file_menu.add_separator()
        file_menu.add_command(label="退出", command=self.root.quit)
        
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="帮助", menu=help_menu)
        help_menu.add_command(label="关于", command=self.show_about)
        
    def create_main_layout(self):
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        left_frame = ttk.LabelFrame(main_frame, text="文件信息与列选择", padding="10")
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=(0, 5))
        
        self.create_file_info_panel(left_frame)
        
        right_frame = ttk.Frame(main_frame)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.notebook = ttk.Notebook(right_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        self.create_data_preview_tab()
        self.create_stats_analysis_tab()
        self.create_data_cleaning_tab()
        self.create_group_stats_tab()
        self.create_visualization_tab()
        
    def create_file_info_panel(self, parent):
        file_frame = ttk.Frame(parent)
        file_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(file_frame, text="文件:").pack(side=tk.LEFT)
        self.file_label = ttk.Label(file_frame, text="未选择文件", foreground="gray")
        self.file_label.pack(side=tk.LEFT, padx=(5, 0))
        
        ttk.Button(file_frame, text="浏览...", command=self.open_file).pack(side=tk.RIGHT)
        
        info_frame = ttk.LabelFrame(parent, text="数据概览", padding="5")
        info_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.info_text = tk.Text(info_frame, height=6, width=30, state=tk.DISABLED)
        self.info_text.pack(fill=tk.X)
        
        columns_frame = ttk.LabelFrame(parent, text="列选择", padding="5")
        columns_frame.pack(fill=tk.BOTH, expand=True)
        
        self.column_listbox = tk.Listbox(columns_frame, selectmode=tk.EXTENDED, height=15)
        self.column_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        scrollbar = ttk.Scrollbar(columns_frame, orient=tk.VERTICAL, command=self.column_listbox.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.column_listbox.config(yscrollcommand=scrollbar.set)
        
    def create_data_preview_tab(self):
        tab = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(tab, text="数据预览")
        
        control_frame = ttk.Frame(tab)
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(control_frame, text="显示行数:").pack(side=tk.LEFT)
        self.preview_rows_var = tk.StringVar(value="20")
        ttk.Entry(control_frame, textvariable=self.preview_rows_var, width=10).pack(side=tk.LEFT, padx=(5, 10))
        
        ttk.Button(control_frame, text="刷新预览", command=self.refresh_data_preview).pack(side=tk.LEFT)
        
        self.data_text = scrolledtext.ScrolledText(tab, wrap=tk.NONE, font=("Consolas", 9))
        self.data_text.pack(fill=tk.BOTH, expand=True)
        
    def create_stats_analysis_tab(self):
        tab = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(tab, text="统计分析")
        
        control_frame = ttk.LabelFrame(tab, text="统计选项", padding="10")
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        row1 = ttk.Frame(control_frame)
        row1.pack(fill=tk.X, pady=5)
        
        ttk.Label(row1, text="X轴列:").pack(side=tk.LEFT)
        self.stats_x_var = tk.StringVar()
        self.stats_x_combo = ttk.Combobox(row1, textvariable=self.stats_x_var, width=20)
        self.stats_x_combo.pack(side=tk.LEFT, padx=(5, 20))
        
        ttk.Label(row1, text="Y轴列:").pack(side=tk.LEFT)
        self.stats_y_var = tk.StringVar()
        self.stats_y_combo = ttk.Combobox(row1, textvariable=self.stats_y_var, width=20)
        self.stats_y_combo.pack(side=tk.LEFT, padx=(5, 0))
        
        row2 = ttk.Frame(control_frame)
        row2.pack(fill=tk.X, pady=5)
        
        ttk.Button(row2, text="基础统计", command=self.show_basic_stats).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(row2, text="高级统计(X轴)", command=self.show_advanced_stats_x).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(row2, text="高级统计(Y轴)", command=self.show_advanced_stats_y).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(row2, text="相关性分析", command=self.show_correlation_stats).pack(side=tk.LEFT, padx=(0, 10))
        
        results_frame = ttk.LabelFrame(tab, text="统计结果", padding="10")
        results_frame.pack(fill=tk.BOTH, expand=True)
        
        self.stats_text = scrolledtext.ScrolledText(results_frame, wrap=tk.WORD, font=("Consolas", 10))
        self.stats_text.pack(fill=tk.BOTH, expand=True)
        
    def create_data_cleaning_tab(self):
        tab = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(tab, text="数据清洗")
        
        left_clean_frame = ttk.Frame(tab)
        left_clean_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        quality_frame = ttk.LabelFrame(left_clean_frame, text="数据质量分析", padding="10")
        quality_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(quality_frame, text="分析数据质量", command=self.analyze_quality).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(quality_frame, text="一键清洗数据", command=self.one_click_clean).pack(side=tk.LEFT)
        
        self.quality_text = scrolledtext.ScrolledText(quality_frame, height=8, wrap=tk.WORD, font=("Consolas", 9))
        self.quality_text.pack(fill=tk.X, pady=(10, 0))
        
        missing_frame = ttk.LabelFrame(left_clean_frame, text="缺失值处理", padding="10")
        missing_frame.pack(fill=tk.X, pady=(0, 10))
        
        row_m1 = ttk.Frame(missing_frame)
        row_m1.pack(fill=tk.X, pady=5)
        
        ttk.Label(row_m1, text="处理策略:").pack(side=tk.LEFT)
        self.missing_strategy_var = tk.StringVar(value="mean")
        missing_strategies = [
            ("删除行", "drop"),
            ("删除列", "drop_column"),
            ("均值填充", "mean"),
            ("中位数填充", "median"),
            ("众数填充", "mode"),
            ("常数填充", "constant")
        ]
        self.missing_strategy_combo = ttk.Combobox(
            row_m1, textvariable=self.missing_strategy_var,
            values=[s[1] for s in missing_strategies], width=15
        )
        self.missing_strategy_combo.pack(side=tk.LEFT, padx=(5, 20))
        
        ttk.Label(row_m1, text="填充值(常数):").pack(side=tk.LEFT)
        self.missing_fill_var = tk.StringVar(value="0")
        ttk.Entry(row_m1, textvariable=self.missing_fill_var, width=10).pack(side=tk.LEFT, padx=(5, 20))
        
        ttk.Button(row_m1, text="应用", command=self.apply_missing_handling).pack(side=tk.LEFT)
        
        duplicate_frame = ttk.LabelFrame(left_clean_frame, text="重复值处理", padding="10")
        duplicate_frame.pack(fill=tk.X, pady=(0, 10))
        
        row_d1 = ttk.Frame(duplicate_frame)
        row_d1.pack(fill=tk.X, pady=5)
        
        ttk.Label(row_d1, text="保留策略:").pack(side=tk.LEFT)
        self.duplicate_keep_var = tk.StringVar(value="first")
        duplicate_keeps = [("保留第一个", "first"), ("保留最后一个", "last"), ("删除所有", False)]
        self.duplicate_keep_combo = ttk.Combobox(
            row_d1, textvariable=self.duplicate_keep_var,
            values=["first", "last", "False"], width=15
        )
        self.duplicate_keep_combo.pack(side=tk.LEFT, padx=(5, 20))
        
        ttk.Button(row_d1, text="删除重复值", command=self.remove_duplicates).pack(side=tk.LEFT)
        
        outlier_frame = ttk.LabelFrame(left_clean_frame, text="异常值处理", padding="10")
        outlier_frame.pack(fill=tk.X, pady=(0, 10))
        
        row_o1 = ttk.Frame(outlier_frame)
        row_o1.pack(fill=tk.X, pady=5)
        
        ttk.Label(row_o1, text="检测方法:").pack(side=tk.LEFT)
        self.outlier_method_var = tk.StringVar(value="iqr")
        outlier_methods = [("IQR方法", "iqr"), ("Z-score", "zscore")]
        self.outlier_method_combo = ttk.Combobox(
            row_o1, textvariable=self.outlier_method_var,
            values=["iqr", "zscore"], width=15
        )
        self.outlier_method_combo.pack(side=tk.LEFT, padx=(5, 20))
        
        ttk.Label(row_o1, text="处理方式:").pack(side=tk.LEFT)
        self.outlier_action_var = tk.StringVar(value="remove")
        outlier_actions = [("删除", "remove"), ("裁剪", "cap"), ("标记", "mark")]
        self.outlier_action_combo = ttk.Combobox(
            row_o1, textvariable=self.outlier_action_var,
            values=["remove", "cap", "mark"], width=15
        )
        self.outlier_action_combo.pack(side=tk.LEFT, padx=(5, 20))
        
        ttk.Label(row_o1, text="因子:").pack(side=tk.LEFT)
        self.outlier_factor_var = tk.StringVar(value="1.5")
        ttk.Entry(row_o1, textvariable=self.outlier_factor_var, width=8).pack(side=tk.LEFT, padx=(5, 20))
        
        ttk.Button(row_o1, text="应用", command=self.apply_outlier_handling).pack(side=tk.LEFT)
        
        right_clean_frame = ttk.LabelFrame(tab, text="清洗后数据保存", padding="10")
        right_clean_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=False)
        
        ttk.Button(right_clean_frame, text="保存清洗后数据", command=self.save_cleaned_data).pack(pady=5)
        ttk.Button(right_clean_frame, text="使用清洗后数据", command=self.use_cleaned_data).pack(pady=5)
        ttk.Button(right_clean_frame, text="重置为原始数据", command=self.reset_to_original).pack(pady=5)
        
    def create_group_stats_tab(self):
        tab = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(tab, text="分组统计")
        
        control_frame = ttk.LabelFrame(tab, text="分组选项", padding="10")
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        row1 = ttk.Frame(control_frame)
        row1.pack(fill=tk.X, pady=5)
        
        ttk.Label(row1, text="分组列:").pack(side=tk.LEFT)
        self.group_by_var = tk.StringVar()
        self.group_by_combo = ttk.Combobox(row1, textvariable=self.group_by_var, width=20)
        self.group_by_combo.pack(side=tk.LEFT, padx=(5, 20))
        
        ttk.Label(row1, text="聚合列:").pack(side=tk.LEFT)
        self.agg_columns_var = tk.StringVar()
        self.agg_columns_combo = ttk.Combobox(row1, textvariable=self.agg_columns_var, width=20)
        self.agg_columns_combo.pack(side=tk.LEFT, padx=(5, 0))
        
        row2 = ttk.Frame(control_frame)
        row2.pack(fill=tk.X, pady=5)
        
        ttk.Label(row2, text="聚合函数:").pack(side=tk.LEFT)
        
        self.agg_mean_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row2, text="均值(mean)", variable=self.agg_mean_var).pack(side=tk.LEFT, padx=(10, 0))
        
        self.agg_sum_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row2, text="求和(sum)", variable=self.agg_sum_var).pack(side=tk.LEFT, padx=(10, 0))
        
        self.agg_count_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row2, text="计数(count)", variable=self.agg_count_var).pack(side=tk.LEFT, padx=(10, 0))
        
        self.agg_min_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(row2, text="最小值(min)", variable=self.agg_min_var).pack(side=tk.LEFT, padx=(10, 0))
        
        self.agg_max_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(row2, text="最大值(max)", variable=self.agg_max_var).pack(side=tk.LEFT, padx=(10, 0))
        
        self.agg_median_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(row2, text="中位数(median)", variable=self.agg_median_var).pack(side=tk.LEFT, padx=(10, 0))
        
        self.agg_std_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(row2, text="标准差(std)", variable=self.agg_std_var).pack(side=tk.LEFT, padx=(10, 0))
        
        row3 = ttk.Frame(control_frame)
        row3.pack(fill=tk.X, pady=5)
        
        ttk.Button(row3, text="执行分组统计", command=self.execute_group_stats).pack(side=tk.LEFT)
        
        results_frame = ttk.LabelFrame(tab, text="分组统计结果", padding="10")
        results_frame.pack(fill=tk.BOTH, expand=True)
        
        self.group_text = scrolledtext.ScrolledText(results_frame, wrap=tk.NONE, font=("Consolas", 9))
        self.group_text.pack(fill=tk.BOTH, expand=True)
        
    def create_visualization_tab(self):
        tab = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(tab, text="可视化")
        
        chart_frame = ttk.LabelFrame(tab, text="图表类型", padding="10")
        chart_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.chart_type_var = tk.StringVar(value="regression")
        chart_types = [
            ("回归图", "regression"),
            ("散点图", "scatter"),
            ("折线图", "line"),
            ("直方图", "histogram"),
            ("箱线图", "box"),
            ("相关性热力图", "heatmap")
        ]
        
        for i, (text, value) in enumerate(chart_types):
            ttk.Radiobutton(
                chart_frame, text=text, value=value,
                variable=self.chart_type_var, command=self.on_chart_type_change
            ).pack(side=tk.LEFT, padx=10)
        
        data_frame = ttk.LabelFrame(tab, text="数据选择", padding="10")
        data_frame.pack(fill=tk.X, pady=(0, 10))
        
        row1 = ttk.Frame(data_frame)
        row1.pack(fill=tk.X, pady=5)
        
        ttk.Label(row1, text="X轴/列1:").pack(side=tk.LEFT)
        self.plot_x_var = tk.StringVar()
        self.plot_x_combo = ttk.Combobox(row1, textvariable=self.plot_x_var, width=20)
        self.plot_x_combo.pack(side=tk.LEFT, padx=(5, 20))
        
        self.plot_y_label = ttk.Label(row1, text="Y轴/列2:")
        self.plot_y_label.pack(side=tk.LEFT)
        self.plot_y_var = tk.StringVar()
        self.plot_y_combo = ttk.Combobox(row1, textvariable=self.plot_y_var, width=20)
        self.plot_y_combo.pack(side=tk.LEFT, padx=(5, 0))
        
        style_frame = ttk.LabelFrame(tab, text="样式设置", padding="10")
        style_frame.pack(fill=tk.X, pady=(0, 10))
        
        row_s1 = ttk.Frame(style_frame)
        row_s1.pack(fill=tk.X, pady=5)
        
        ttk.Label(row_s1, text="颜色主题:").pack(side=tk.LEFT)
        self.theme_var = tk.StringVar(value="default")
        themes = get_available_themes()
        self.theme_combo = ttk.Combobox(row_s1, textvariable=self.theme_var, values=themes, width=15)
        self.theme_combo.pack(side=tk.LEFT, padx=(5, 20))
        
        ttk.Label(row_s1, text="线条样式:").pack(side=tk.LEFT)
        self.line_style_var = tk.StringVar(value="solid")
        line_styles = get_available_line_styles()
        self.line_style_combo = ttk.Combobox(row_s1, textvariable=self.line_style_var, values=line_styles, width=15)
        self.line_style_combo.pack(side=tk.LEFT, padx=(5, 20))
        
        ttk.Label(row_s1, text="标记样式:").pack(side=tk.LEFT)
        self.marker_style_var = tk.StringVar(value="circle")
        marker_styles = get_available_marker_styles()
        self.marker_style_combo = ttk.Combobox(row_s1, textvariable=self.marker_style_var, values=marker_styles, width=15)
        self.marker_style_combo.pack(side=tk.LEFT, padx=(5, 20))
        
        ttk.Label(row_s1, text="字体样式:").pack(side=tk.LEFT)
        self.font_style_var = tk.StringVar(value="default")
        font_styles = get_available_font_styles()
        self.font_style_combo = ttk.Combobox(row_s1, textvariable=self.font_style_var, values=font_styles, width=15)
        self.font_style_combo.pack(side=tk.LEFT, padx=(5, 0))
        
        row_s2 = ttk.Frame(style_frame)
        row_s2.pack(fill=tk.X, pady=5)
        
        self.show_grid_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row_s2, text="显示网格", variable=self.show_grid_var).pack(side=tk.LEFT, padx=(0, 20))
        
        self.show_regression_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row_s2, text="显示回归线", variable=self.show_regression_var).pack(side=tk.LEFT, padx=(0, 20))
        
        ttk.Label(row_s2, text="图表标题:").pack(side=tk.LEFT)
        self.plot_title_var = tk.StringVar()
        ttk.Entry(row_s2, textvariable=self.plot_title_var, width=30).pack(side=tk.LEFT, padx=(5, 0))
        
        plot_frame = ttk.Frame(tab)
        plot_frame.pack(fill=tk.X, pady=(10, 0))
        
        ttk.Button(plot_frame, text="绘制图表", command=self.plot_chart).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(plot_frame, text="保存图表", command=self.save_chart).pack(side=tk.LEFT)
        
        self.chart_display_frame = ttk.LabelFrame(tab, text="图表显示区域", padding="10")
        self.chart_display_frame.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        
        self.chart_placeholder = ttk.Label(self.chart_display_frame, text="请点击\"绘制图表\"按钮生成图表", 
                                            font=("Microsoft YaHei", 12), foreground="gray")
        self.chart_placeholder.pack(expand=True)
        
    def create_status_bar(self):
        self.status_var = tk.StringVar(value="就绪")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        
    def open_file(self):
        filetypes = [
            ("所有支持的文件", "*.csv *.xlsx *.xls *.txt *.json"),
            ("CSV文件", "*.csv"),
            ("Excel文件", "*.xlsx *.xls"),
            ("文本文件", "*.txt"),
            ("JSON文件", "*.json"),
            ("所有文件", "*.*")
        ]
        
        filename = filedialog.askopenfilename(
            title="选择数据文件",
            filetypes=filetypes
        )
        
        if filename:
            self.load_file(filename)
            
    def load_file(self, filename):
        try:
            self.status_var.set(f"正在加载文件: {os.path.basename(filename)}...")
            self.root.update()
            
            self.current_file = filename
            self.df = read_file(filename)
            self.cleaned_df = self.df.copy()
            
            self.file_label.config(text=os.path.basename(filename), foreground="black")
            self.update_column_list()
            self.update_data_info()
            self.refresh_data_preview()
            
            self.status_var.set(f"已加载: {os.path.basename(filename)}")
            
        except Exception as e:
            messagebox.showerror("错误", f"加载文件失败: {str(e)}")
            self.status_var.set("加载失败")
            
    def update_column_list(self):
        if self.df is None:
            return
            
        self.column_listbox.delete(0, tk.END)
        columns = list(self.df.columns)
        
        for col in columns:
            dtype = str(self.df[col].dtype)
            self.column_listbox.insert(tk.END, f"{col} ({dtype})")
            
        for combo in [self.stats_x_combo, self.stats_y_combo, 
                       self.group_by_combo, self.agg_columns_combo,
                       self.plot_x_combo, self.plot_y_combo]:
            combo['values'] = columns
            
    def update_data_info(self):
        if self.df is None:
            return
            
        self.info_text.config(state=tk.NORMAL)
        self.info_text.delete(1.0, tk.END)
        
        info = f"行数: {len(self.df)}\n"
        info += f"列数: {len(self.df.columns)}\n"
        info += f"缺失值总数: {self.df.isnull().sum().sum()}\n"
        info += f"重复行数: {self.df.duplicated().sum()}\n"
        info += f"内存占用: {self.df.memory_usage().sum() / 1024:.2f} KB"
        
        self.info_text.insert(tk.END, info)
        self.info_text.config(state=tk.DISABLED)
        
    def refresh_data_preview(self):
        if self.df is None:
            self.data_text.delete(1.0, tk.END)
            self.data_text.insert(tk.END, "请先加载数据文件")
            return
            
        try:
            rows = int(self.preview_rows_var.get())
        except ValueError:
            rows = 20
            
        df_to_show = self.cleaned_df if self.cleaned_df is not None else self.df
        
        self.data_text.delete(1.0, tk.END)
        
        preview_str = df_to_show.head(rows).to_string()
        self.data_text.insert(tk.END, preview_str)
        
    def show_basic_stats(self):
        if self.df is None:
            messagebox.showwarning("警告", "请先加载数据文件")
            return
            
        x_col = self.stats_x_var.get()
        y_col = self.stats_y_var.get()
        
        if not x_col or not y_col:
            messagebox.showwarning("警告", "请选择X轴和Y轴列")
            return
            
        try:
            xstats, ystats = stats_columns(self.current_file, x_col, y_col)
            
            self.stats_text.delete(1.0, tk.END)
            self.stats_text.insert(tk.END, f"=== {x_col} 基础统计 ===\n")
            self.stats_text.insert(tk.END, str(xstats))
            self.stats_text.insert(tk.END, f"\n\n=== {y_col} 基础统计 ===\n")
            self.stats_text.insert(tk.END, str(ystats))
            
        except Exception as e:
            messagebox.showerror("错误", f"统计失败: {str(e)}")
            
    def show_advanced_stats_x(self):
        if self.df is None:
            messagebox.showwarning("警告", "请先加载数据文件")
            return
            
        col = self.stats_x_var.get()
        if not col:
            messagebox.showwarning("警告", "请选择X轴列")
            return
            
        try:
            stats_dict = advanced_stats(self.current_file, col)
            formatted = format_stats_for_display(stats_dict, col)
            
            self.stats_text.delete(1.0, tk.END)
            self.stats_text.insert(tk.END, formatted)
            
        except Exception as e:
            messagebox.showerror("错误", f"统计失败: {str(e)}")
            
    def show_advanced_stats_y(self):
        if self.df is None:
            messagebox.showwarning("警告", "请先加载数据文件")
            return
            
        col = self.stats_y_var.get()
        if not col:
            messagebox.showwarning("警告", "请选择Y轴列")
            return
            
        try:
            stats_dict = advanced_stats(self.current_file, col)
            formatted = format_stats_for_display(stats_dict, col)
            
            self.stats_text.delete(1.0, tk.END)
            self.stats_text.insert(tk.END, formatted)
            
        except Exception as e:
            messagebox.showerror("错误", f"统计失败: {str(e)}")
            
    def show_correlation_stats(self):
        if self.df is None:
            messagebox.showwarning("警告", "请先加载数据文件")
            return
            
        x_col = self.stats_x_var.get()
        y_col = self.stats_y_var.get()
        
        if not x_col or not y_col:
            messagebox.showwarning("警告", "请选择X轴和Y轴列")
            return
            
        try:
            corr_dict = correlation_stats(self.current_file, x_col, y_col)
            formatted = format_correlation_for_display(corr_dict, x_col, y_col)
            
            self.stats_text.delete(1.0, tk.END)
            self.stats_text.insert(tk.END, formatted)
            
        except Exception as e:
            messagebox.showerror("错误", f"相关性分析失败: {str(e)}")
            
    def analyze_quality(self):
        if self.df is None:
            messagebox.showwarning("警告", "请先加载数据文件")
            return
            
        try:
            self.status_var.set("正在分析数据质量...")
            self.root.update()
            
            quality_report, _ = analyze_data_quality(self.current_file)
            formatted = format_quality_report_for_display(quality_report)
            
            self.quality_text.delete(1.0, tk.END)
            self.quality_text.insert(tk.END, formatted)
            
            self.status_var.set("数据质量分析完成")
            
        except Exception as e:
            messagebox.showerror("错误", f"分析失败: {str(e)}")
            self.status_var.set("分析失败")
            
    def one_click_clean(self):
        if self.df is None:
            messagebox.showwarning("警告", "请先加载数据文件")
            return
            
        try:
            self.status_var.set("正在执行一键清洗...")
            self.root.update()
            
            missing_strategy = self.missing_strategy_var.get()
            fill_value = None
            if missing_strategy == 'constant':
                try:
                    fill_value = float(self.missing_fill_var.get())
                except ValueError:
                    fill_value = self.missing_fill_var.get()
                    
            outlier_method = self.outlier_method_var.get()
            outlier_action = self.outlier_action_var.get()
            try:
                outlier_factor = float(self.outlier_factor_var.get())
            except ValueError:
                outlier_factor = 1.5
                
            self.cleaned_df, report = clean_data_pipeline(
                self.current_file,
                missing_strategy=missing_strategy,
                missing_fill_value=fill_value,
                remove_duplicates_flag=True,
                outlier_method=outlier_method,
                outlier_action=outlier_action,
                outlier_factor=outlier_factor
            )
            
            summary = report.get('summary', {})
            result_msg = f"清洗完成!\n"
            result_msg += f"原始行数: {summary.get('original_rows', 'N/A')}\n"
            result_msg += f"清洗后行数: {summary.get('cleaned_rows', 'N/A')}\n"
            result_msg += f"删除行数: {summary.get('rows_removed', 'N/A')}"
            
            messagebox.showinfo("清洗完成", result_msg)
            self.refresh_data_preview()
            self.update_data_info()
            
            self.status_var.set("一键清洗完成")
            
        except Exception as e:
            messagebox.showerror("错误", f"清洗失败: {str(e)}")
            self.status_var.set("清洗失败")
            
    def apply_missing_handling(self):
        if self.cleaned_df is None:
            messagebox.showwarning("警告", "请先加载数据文件")
            return
            
        try:
            strategy = self.missing_strategy_var.get()
            fill_value = None
            
            if strategy == 'constant':
                try:
                    fill_value = float(self.missing_fill_var.get())
                except ValueError:
                    fill_value = self.missing_fill_var.get()
                    
            self.cleaned_df, report = handle_missing_values(
                self.cleaned_df, strategy=strategy, fill_value=fill_value
            )
            
            messagebox.showinfo("完成", f"缺失值处理完成!\n{report.get('action', '')}")
            self.refresh_data_preview()
            self.update_data_info()
            
        except Exception as e:
            messagebox.showerror("错误", f"处理失败: {str(e)}")
            
    def remove_duplicates(self):
        if self.cleaned_df is None:
            messagebox.showwarning("警告", "请先加载数据文件")
            return
            
        try:
            keep = self.duplicate_keep_var.get()
            if keep == 'False':
                keep = False
                
            self.cleaned_df, report = remove_duplicates(self.cleaned_df, keep=keep)
            
            messagebox.showinfo("完成", f"重复值处理完成!\n删除了 {report.get('duplicates_removed', 0)} 行")
            self.refresh_data_preview()
            self.update_data_info()
            
        except Exception as e:
            messagebox.showerror("错误", f"处理失败: {str(e)}")
            
    def apply_outlier_handling(self):
        if self.cleaned_df is None:
            messagebox.showwarning("警告", "请先加载数据文件")
            return
            
        try:
            method = self.outlier_method_var.get()
            action = self.outlier_action_var.get()
            try:
                factor = float(self.outlier_factor_var.get())
            except ValueError:
                factor = 1.5
                
            self.cleaned_df, report = handle_outliers(
                self.cleaned_df, method=method, action=action, factor=factor
            )
            
            messagebox.showinfo("完成", f"异常值处理完成!\n检测到 {report.get('total_outliers', 0)} 个异常值")
            self.refresh_data_preview()
            self.update_data_info()
            
        except Exception as e:
            messagebox.showerror("错误", f"处理失败: {str(e)}")
            
    def save_cleaned_data(self):
        if self.cleaned_df is None:
            messagebox.showwarning("警告", "没有可保存的数据")
            return
            
        filetypes = [
            ("CSV文件", "*.csv"),
            ("Excel文件", "*.xlsx"),
            ("JSON文件", "*.json")
        ]
        
        filename = filedialog.asksaveasfilename(
            title="保存清洗后数据",
            filetypes=filetypes,
            defaultextension=".csv"
        )
        
        if filename:
            try:
                ext = os.path.splitext(filename)[1].lower()
                if ext == '.csv':
                    self.cleaned_df.to_csv(filename, index=False)
                elif ext in ['.xlsx', '.xls']:
                    self.cleaned_df.to_excel(filename, index=False)
                elif ext == '.json':
                    self.cleaned_df.to_json(filename, orient='records')
                else:
                    self.cleaned_df.to_csv(filename, index=False)
                    
                messagebox.showinfo("成功", f"数据已保存到: {filename}")
                
            except Exception as e:
                messagebox.showerror("错误", f"保存失败: {str(e)}")
                
    def use_cleaned_data(self):
        if self.cleaned_df is not None:
            self.df = self.cleaned_df.copy()
            messagebox.showinfo("完成", "已将清洗后数据设为当前数据")
            self.update_column_list()
            self.update_data_info()
        else:
            messagebox.showwarning("警告", "没有清洗后的数据")
            
    def reset_to_original(self):
        if self.current_file:
            try:
                self.df = read_file(self.current_file)
                self.cleaned_df = self.df.copy()
                self.update_column_list()
                self.update_data_info()
                self.refresh_data_preview()
                messagebox.showinfo("完成", "已重置为原始数据")
            except Exception as e:
                messagebox.showerror("错误", f"重置失败: {str(e)}")
                
    def execute_group_stats(self):
        if self.df is None:
            messagebox.showwarning("警告", "请先加载数据文件")
            return
            
        group_col = self.group_by_var.get()
        if not group_col:
            messagebox.showwarning("警告", "请选择分组列")
            return
            
        agg_functions = []
        if self.agg_mean_var.get():
            agg_functions.append('mean')
        if self.agg_sum_var.get():
            agg_functions.append('sum')
        if self.agg_count_var.get():
            agg_functions.append('count')
        if self.agg_min_var.get():
            agg_functions.append('min')
        if self.agg_max_var.get():
            agg_functions.append('max')
        if self.agg_median_var.get():
            agg_functions.append('median')
        if self.agg_std_var.get():
            agg_functions.append('std')
            
        if not agg_functions:
            messagebox.showwarning("警告", "请至少选择一个聚合函数")
            return
            
        try:
            self.status_var.set("正在执行分组统计...")
            self.root.update()
            
            agg_columns = [self.agg_columns_var.get()] if self.agg_columns_var.get() else None
            
            result_flat, result, report = group_by_stats(
                self.current_file, group_col,
                agg_columns=agg_columns,
                agg_functions=agg_functions
            )
            
            formatted = format_group_stats_for_display(result_flat, report)
            
            self.group_text.delete(1.0, tk.END)
            self.group_text.insert(tk.END, formatted)
            self.group_text.insert(tk.END, "\n\n" + "="*60 + "\n详细数据:\n")
            self.group_text.insert(tk.END, result.to_string())
            
            self.status_var.set("分组统计完成")
            
        except Exception as e:
            messagebox.showerror("错误", f"分组统计失败: {str(e)}")
            self.status_var.set("分组统计失败")
            
    def on_chart_type_change(self):
        chart_type = self.chart_type_var.get()
        
        if chart_type in ['histogram', 'box', 'heatmap']:
            self.plot_y_label.config(state=tk.DISABLED)
            self.plot_y_combo.config(state=tk.DISABLED)
        else:
            self.plot_y_label.config(state=tk.NORMAL)
            self.plot_y_combo.config(state=tk.NORMAL)
            
    def plot_chart(self):
        if self.df is None:
            messagebox.showwarning("警告", "请先加载数据文件")
            return
            
        chart_type = self.chart_type_var.get()
        
        x_col = self.plot_x_var.get()
        y_col = self.plot_y_var.get()
        
        if chart_type not in ['histogram', 'box', 'heatmap']:
            if not x_col or not y_col:
                messagebox.showwarning("警告", "请选择X轴和Y轴列")
                return
        else:
            if not x_col and chart_type != 'heatmap':
                messagebox.showwarning("警告", "请选择列")
                return
                
        theme = self.theme_var.get()
        show_grid = self.show_grid_var.get()
        line_style = self.line_style_var.get()
        marker_style = self.marker_style_var.get()
        font_style = self.font_style_var.get()
        show_regression = self.show_regression_var.get()
        title = self.plot_title_var.get() or None
        
        try:
            self.status_var.set(f"正在绘制 {chart_type}...")
            self.root.update()
            
            plot_creator = PLOT_CREATORS.get(chart_type)
            if plot_creator is None:
                messagebox.showerror("错误", f"未知的图表类型: {chart_type}")
                return
            
            df_to_use = self.cleaned_df if self.cleaned_df is not None else self.df
            
            if chart_type == 'regression':
                fig = plot_creator(
                    df_to_use, x_col, y_col,
                    theme=theme, show_grid=show_grid,
                    line_style=line_style, marker_style=marker_style,
                    font_style=font_style, show_regression=show_regression,
                    title=title
                )
            elif chart_type == 'scatter':
                fig = plot_creator(
                    df_to_use, x_col, y_col,
                    theme=theme, show_grid=show_grid,
                    marker_style=marker_style, font_style=font_style,
                    title=title
                )
            elif chart_type == 'line':
                fig = plot_creator(
                    df_to_use, x_col, y_col,
                    theme=theme, show_grid=show_grid,
                    line_style=line_style, font_style=font_style,
                    title=title
                )
            elif chart_type == 'histogram':
                fig = plot_creator(
                    df_to_use, x_col,
                    theme=theme, show_grid=show_grid,
                    font_style=font_style, title=title
                )
            elif chart_type == 'box':
                fig = plot_creator(
                    df_to_use, x_col,
                    theme=theme, show_grid=show_grid,
                    font_style=font_style, title=title
                )
            elif chart_type == 'heatmap':
                fig = plot_creator(
                    df_to_use, theme=theme,
                    font_style=font_style, title=title
                )
            
            self._display_chart(fig)
            self.status_var.set("图表绘制完成")
            
        except Exception as e:
            messagebox.showerror("错误", f"绘制图表失败: {str(e)}")
            import traceback
            traceback.print_exc()
            self.status_var.set("图表绘制失败")
    
    def _display_chart(self, fig):
        """将图表嵌入到Tkinter窗口中"""
        if self.current_canvas is not None:
            self.current_canvas.get_tk_widget().pack_forget()
            self.current_canvas = None
        
        if self.current_toolbar is not None:
            self.current_toolbar.pack_forget()
            self.current_toolbar = None
        
        try:
            self.chart_placeholder.pack_forget()
        except:
            pass
        
        self.current_figure = fig
        
        self.current_canvas = FigureCanvasTkAgg(fig, master=self.chart_display_frame)
        self.current_canvas.draw()
        self.current_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        self.current_toolbar = NavigationToolbar2Tk(self.current_canvas, self.chart_display_frame)
        self.current_toolbar.update()
        self.current_toolbar.pack(side=tk.BOTTOM, fill=tk.X)
    
    def save_chart(self):
        """保存当前图表"""
        if self.current_figure is None:
            messagebox.showwarning("警告", "没有可保存的图表")
            return
        
        filetypes = [
            ("PNG图片", "*.png"),
            ("JPEG图片", "*.jpg"),
            ("PDF文件", "*.pdf"),
            ("SVG文件", "*.svg"),
            ("所有文件", "*.*")
        ]
        
        filename = filedialog.asksaveasfilename(
            title="保存图表",
            filetypes=filetypes,
            defaultextension=".png"
        )
        
        if filename:
            try:
                self.current_figure.savefig(filename, dpi=300, bbox_inches='tight')
                messagebox.showinfo("成功", f"图表已保存到: {filename}")
            except Exception as e:
                messagebox.showerror("错误", f"保存图表失败: {str(e)}")
            
    def show_about(self):
        about_text = """数据分析可视化系统 v2.0

功能特性:
• 多格式文件支持: CSV, Excel, TXT, JSON
• 高级统计分析: 方差、四分位数、峰度、偏度、相关系数
• 数据清洗: 缺失值处理、重复值去重、异常值筛选
• 分组统计: 均值、求和、计数等维度聚合
• 可视化: 回归图、散点图、折线图、直方图、箱线图、热力图
• 样式自定义: 颜色主题、线条样式、字体调整

基于:
• Python + Tkinter
• Pandas, NumPy, SciPy
• Matplotlib, Seaborn
"""
        messagebox.showinfo("关于", about_text)

def main():
    root = tk.Tk()
    app = DataAnalysisApp(root)
    root.mainloop()

if __name__ == '__main__':
    main()
