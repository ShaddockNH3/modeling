import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates # 用于更好地格式化日期x轴
import traceback # 用于打印更详细的错误信息

# 这个是一个一个的

# --- 文件路径和列名设定 (与之前误差计算脚本一致) ---
INPUT_EXCEL_PATH = 'results.xlsx'
INPUT_SHEET_NAME = 'day'

ACTUAL_POWER_COL = 'Huang_E4102_kW'
CAPACITY_COL = 'P_install' # 作为公式中的 Ci
PREDICTION_COLUMNS = [
    'predicted_power_actual',          # 线性回归
    'predicted_power_actual_svr',      # SVR
    'predicted_power_actual_lstm_nwp', # LSTM
    'predicted_power_actual_tf_nwp'    # Transformer
]
MODEL_NAMES = [ # 用于图例和标题
    'Linear Regression',
    'SVR',
    'LSTM (NWP)',
    'Transformer (NWP)'
]

# 白昼判断阈值
DAYLIGHT_THRESHOLD_MW = 0.01 

def plot_normalized_error_scatter(df_results, actual_col, pred_col, capacity_col, model_name_for_plot):
    """
    计算并绘制基于容量归一化的瞬时误差随时间变化的散点图 (仅白昼)。
    """
    print(f"\n喵~ 正在为模型 '{model_name_for_plot}' 准备瞬时归一化误差散点图数据...")

    # 筛选白昼时段且容量有效的数据点
    # 确保这些列都存在
    if not all(c in df_results.columns for c in [actual_col, pred_col, capacity_col]):
        print(f"  喵呜！模型 '{model_name_for_plot}' 的数据中缺少必要的列，无法绘图。")
        return

    valid_capacity_mask = (df_results[capacity_col].notna()) & (df_results[capacity_col] > 1e-6) # 容量大于一个极小正数
    daylight_mask = df_results[actual_col] > DAYLIGHT_THRESHOLD_MW
    valid_pred_mask = df_results[pred_col].notna() # 确保预测值也非空
    
    final_mask = daylight_mask & valid_capacity_mask & valid_pred_mask

    if not final_mask.any():
        print(f"  喵呜！模型 '{model_name_for_plot}' 在筛选后没有有效的白昼数据点，无法绘制误差图。")
        return

    df_daylight = df_results[final_mask].copy()

    # 计算瞬时归一化误差 (实际 - 预测) / 容量
    # Er_i = (P_actual_i - P_pred_i) / C_i
    df_daylight['normalized_error'] = (df_daylight[actual_col] - df_daylight[pred_col]) / df_daylight[capacity_col]
    
    num_points = len(df_daylight)
    if num_points == 0:
        print(f"  喵呜！计算瞬时归一化误差后，模型 '{model_name_for_plot}' 没有数据点可供绘图。")
        return
        
    print(f"  将为 '{model_name_for_plot}' 绘制 {num_points} 个数据点的瞬时归一化误差...")

    plt.figure(figsize=(18, 7)) # 把画布调大一点，看得更清楚
    # 使用散点图，并让点小一些，透明一些，以便观察趋势
    plt.scatter(df_daylight.index, df_daylight['normalized_error'], 
                alpha=0.6, s=10, label=f'瞬时归一化误差 ({model_name_for_plot})',
                edgecolors='none') # 去掉点的边缘，让图更清爽
    
    plt.title(f'模型 "{model_name_for_plot}" 的瞬时归一化误差随时间变化散点图 (仅白昼)', fontsize=16)
    plt.xlabel('日期时间 (Date-Time)', fontsize=12)
    plt.ylabel('瞬时归一化误差 ((实际-预测)/容量)', fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.6) # 用虚线网格
    plt.axhline(0, color='red', linestyle='--', linewidth=1.0, label='零误差线') # 零误差参考线
    
    # 格式化X轴日期显示
    # 让日期显示得更漂亮，并且自动选择合适的刻度数量
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
    plt.gca().xaxis.set_major_locator(plt.MaxNLocator(10)) # 最多显示10个主刻度
    plt.xticks(rotation=30, ha='right') # 旋转日期标签，避免重叠
    
    plt.legend(fontsize=10)
    plt.tight_layout() # 自动调整子图参数，使之填充整个图像区域
    
    # 保存图像 (可选，但推荐)
    # 清理模型名称，使其适合作为文件名
    safe_model_name = "".join(c if c.isalnum() else "_" for c in model_name_for_plot)
    plot_filename = f"normalized_error_scatter_{safe_model_name}.png"
    try:
        plt.savefig(plot_filename, dpi=150) # dpi可以提高图像的清晰度
        print(f"  喵~ 图像已保存为: {plot_filename}")
    except Exception as e:
        print(f"喵呜！保存图像 '{plot_filename}' 失败：{e}")
    
    plt.show() # 显示图像


# --- 主程序逻辑 ---
def main_plot_relative_errors():
    """读取数据，并为每个模型绘制相对误差随时间变化的散点图"""
    try:
        print(f"喵~ 正在读取结果文件: '{INPUT_EXCEL_PATH}', 工作表: '{INPUT_SHEET_NAME}'...")
        df_results = pd.read_excel(INPUT_EXCEL_PATH, sheet_name=INPUT_SHEET_NAME)
        print("数据成功载入！")

        # 将 'date' 列转换为datetime对象并设为索引
        if 'date' not in df_results.columns:
            raise KeyError("喵呜！数据中缺少 'date' 列！")
        df_results['date'] = pd.to_datetime(df_results['date'])
        df_results.set_index('date', inplace=True)
        print("'date' 列已设为索引。")

        # 检查必要的列是否存在
        required_cols_for_plot = [ACTUAL_POWER_COL, CAPACITY_COL] + PREDICTION_COLUMNS
        for col in required_cols_for_plot:
            if col not in df_results.columns:
                raise KeyError(f"喵呜！数据中缺少必要的列: '{col}'！请检查Excel文件。")

        # 设置全局字体，支持中文显示 (如果需要，并且系统中有对应字体)
        # 这部分可能需要根据主人的环境调整
        try:
            plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
            plt.rcParams['axes.unicode_minus'] = False   # 解决保存图像是负号'-'显示为方块的问题
            print("喵~ 已尝试设置中文字体为黑体。")
        except Exception as e:
            print(f"喵呜~ 设置中文字体失败，可能需要您手动安装SimHei字体或选择其他可用中文字体: {e}")


        for pred_col, model_name in zip(PREDICTION_COLUMNS, MODEL_NAMES):
            plot_normalized_error_scatter(df_results, ACTUAL_POWER_COL, pred_col, CAPACITY_COL, model_name)
            
        print("\n喵~ 所有选定模型的瞬时归一化误差图都已尝试绘制完成！")

    except FileNotFoundError:
        print(f"喵呜！找不到结果文件 '{INPUT_EXCEL_PATH}'，请检查文件名和路径哦！")
    except KeyError as e:
         print(f"喵呜！数据中好像缺少了名为 '{e}' 的列，请检查Excel文件的列名！")
         traceback.print_exc()
    except Exception as e:
        print(f"喵呜！在绘制误差图时发生了意料之外的错误：{e}")
        traceback.print_exc()

if __name__ == "__main__":
    main_plot_relative_errors()