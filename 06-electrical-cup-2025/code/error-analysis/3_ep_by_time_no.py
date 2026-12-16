import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates # 用于更好地格式化日期轴
import os
import traceback

# 这个是一起的

# --- 文件路径和列名设定 ---
# 假设结果保存在这个文件，并且测试数据在 'day' sheet (根据主人之前的描述)
# 或者如果主人是想用 problem3_LSTM_NWP_forecast_results_vX.xlsx 里的 test sheet，
# 请修改下面的 INPUT_EXCEL_PATH 和 INPUT_SHEET_NAME
# 小猫娘先按照主人描述 "result.xlsx" 和 "day" sheet 来写
INPUT_EXCEL_PATH = 'results.xlsx' 
INPUT_SHEET_NAME = 'day' # 包含测试周期数据和所有模型预测结果的表

ACTUAL_POWER_COL = 'Huang_E4102_kW'
PREDICTION_COL_MAPPING = { # 预测列名 -> 图中显示的友好模型名
    'predicted_power_actual': 'Linear Regression',
    'predicted_power_actual_svr': 'SVR',
    'predicted_power_actual_lstm_nwp': 'LSTM (NWP)',
    'predicted_power_actual_tf_nwp': 'Transformer (NWP)'
}
# 确保这些列名与主人 Excel 文件中的一致！
prediction_columns = list(PREDICTION_COL_MAPPING.keys())
model_names_for_plot = list(PREDICTION_COL_MAPPING.values())

# --- 主绘图逻辑 ---
def plot_weekly_predictions_grid():
    """
    读取测试数据，按周分割，为每个模型在每周的表现绘制对比图，形成4x4网格。
    """
    try:
        print(f"喵~ 正在读取包含预测结果的Excel文件: '{INPUT_EXCEL_PATH}', 工作表: '{INPUT_SHEET_NAME}'...")
        if not os.path.exists(INPUT_EXCEL_PATH):
            print(f"喵呜！找不到文件 '{INPUT_EXCEL_PATH}'！请检查路径。")
            return

        df_test_results = pd.read_excel(INPUT_EXCEL_PATH, sheet_name=INPUT_SHEET_NAME)
        print("测试结果数据成功载入！")

        # 确保 'date' 列是 datetime 类型并设为索引
        if 'date' not in df_test_results.columns:
            raise KeyError("喵呜！数据中找不到 'date' 列，无法按时间处理！")
        df_test_results['date'] = pd.to_datetime(df_test_results['date'])
        df_test_results.set_index('date', inplace=True)
        df_test_results.sort_index(inplace=True) # 确保按时间排序

        # 检查所有需要的列是否存在
        missing_cols = []
        if ACTUAL_POWER_COL not in df_test_results.columns:
            missing_cols.append(ACTUAL_POWER_COL)
        for pred_col in prediction_columns:
            if pred_col not in df_test_results.columns:
                missing_cols.append(pred_col)
        if missing_cols:
            raise KeyError(f"喵呜！DataFrame中缺少以下列: {missing_cols}。请检查Excel文件。")

        # 1. 识别测试周期 (每周的开始时间点)
        #    假设测试数据表中的每个不连续的时间点代表一个新测试周期的开始
        #    或者，如果主人能提供明确的4个测试周的开始日期列表会更精确
        time_diffs = df_test_results.index.to_series().diff()
        is_new_period_start_mask = time_diffs.isnull() | (time_diffs > pd.Timedelta(minutes=15)) # 15分钟是数据间隔
        period_start_dates = df_test_results.index[is_new_period_start_mask].tolist()
        
        if len(period_start_dates) == 0 and not df_test_results.empty: # 如果只有一个连续周期
            period_start_dates = [df_test_results.index[0]]
        elif len(period_start_dates) > 4: # 如果识别出多于4个周期，可能需要调整逻辑或数据
            print(f"喵呜～警告：识别到 {len(period_start_dates)} 个测试周期开始点，但我们期望是4个。将只使用前4个。")
            period_start_dates = period_start_dates[:4]
        elif len(period_start_dates) < 4 and not df_test_results.empty :
             print(f"喵呜～警告：只识别到 {len(period_start_dates)} 个测试周期开始点，但我们期望是4个。将按识别到的周期数绘图。")


        if not period_start_dates:
            print("喵呜！在测试数据中未能识别出任何预测周期！无法绘图。")
            return
            
        print(f"喵~ 识别到 {len(period_start_dates)} 个测试周期的开始日期: {period_start_dates}")

        # 2. 创建4x4的子图网格
        # 我们有 len(period_start_dates) 周，和 len(prediction_columns) 个模型
        # 为了4x4=16张图，这意味着每个模型在每个周都有一张图。
        # 如果周数不足4，或者模型数不足4，4x4可能填不满。
        # 这里的逻辑是：外层循环是周，内层循环是模型。
        # 如果主人是想4行代表4周，4列代表4个模型，那么就是这样。
        
        num_weeks_to_plot = min(len(period_start_dates), 4) # 最多画4周
        num_models_to_plot = min(len(prediction_columns), 4) # 最多画4个模型

        if num_weeks_to_plot == 0 or num_models_to_plot == 0:
            print("喵呜！没有足够的周数或模型来进行4x4绘图。")
            return

        fig, axes = plt.subplots(num_weeks_to_plot, num_models_to_plot, 
                                 figsize=(num_models_to_plot * 5, num_weeks_to_plot * 4), 
                                 sharex=False, sharey=True) # Y轴可以共享，X轴因为日期不同不共享
        
        # 如果只有一个图 (1周1模型)，axes不是数组，需要处理
        if num_weeks_to_plot == 1 and num_models_to_plot == 1:
            axes = np.array([[axes]])
        elif num_weeks_to_plot == 1:
            axes = axes.reshape(1, -1)
        elif num_models_to_plot == 1:
            axes = axes.reshape(-1, 1)


        plot_count = 0
        for week_idx, start_date in enumerate(period_start_dates):
            if week_idx >= num_weeks_to_plot: break # 最多画4周

            # 确定这一周的数据范围
            # 假设每周都是标准的7天，15分钟间隔
            end_date = start_date + pd.Timedelta(days=7) - pd.Timedelta(minutes=15)
            df_week = df_test_results.loc[start_date:end_date]

            if df_week.empty:
                print(f"喵呜~ 第 {week_idx+1} 周 (从 {start_date} 开始) 数据为空，跳过绘图。")
                # 如果某行为空，对应的子图也应该留空或标记
                for model_idx in range(num_models_to_plot):
                    ax = axes[week_idx, model_idx]
                    ax.text(0.5, 0.5, 'No data for this week', horizontalalignment='center', verticalalignment='center', transform=ax.transAxes)
                    ax.set_xticks([])
                    ax.set_yticks([])
                continue

            print(f"\n--- 正在绘制第 {week_idx+1} 周 (从 {start_date} 到 {end_date}) 的图像 ---")

            for model_idx, pred_col_name in enumerate(prediction_columns):
                if model_idx >= num_models_to_plot: break # 最多画4个模型
                
                ax = axes[week_idx, model_idx]
                model_friendly_name = PREDICTION_COL_MAPPING.get(pred_col_name, pred_col_name)

                ax.plot(df_week.index, df_week[ACTUAL_POWER_COL], label='Actual Power (实际功率)', color='blue', alpha=0.8)
                ax.plot(df_week.index, df_week[pred_col_name], label=f'{model_friendly_name} (预测功率)', color='red', linestyle='--', alpha=0.8)
                
                ax.set_title(f"Week {week_idx+1} ({start_date.strftime('%Y-%m-%d')}) - {model_friendly_name}", fontsize=10)
                ax.set_ylabel("Power (MW/kW?)", fontsize=8) # 主人确认功率单位哦
                ax.legend(fontsize=7)
                ax.grid(True, linestyle=':', alpha=0.7)

                # 格式化X轴日期显示
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %Hh')) # 例如 "02-22 07h"
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=7)
                
                plot_count += 1
        
        # 如果有些子图因为周数或模型数不够而未使用，可以隐藏它们
        total_plots_expected = num_weeks_to_plot * num_models_to_plot
        if plot_count < total_plots_expected : # 这种情况应该不会发生，因为我们限制了循环
             for i in range(plot_count, total_plots_expected):
                 row = i // num_models_to_plot
                 col = i % num_models_to_plot
                 if row < num_weeks_to_plot and col < num_models_to_plot:
                    fig.delaxes(axes[row,col])


        plt.tight_layout(pad=2.0) # 调整子图布局，防止重叠
        
        output_plot_path = "prediction_weekly_comparison_grid.png" # 可以保存为图片
        plt.savefig(output_plot_path, dpi=300)
        print(f"\n喵~ 所有对比图已绘制完成，并保存为 {output_plot_path}！")
        plt.show()

    except FileNotFoundError:
        print(f"喵呜！找不到结果文件 '{INPUT_EXCEL_PATH}'，请检查文件名和路径哦！")
    except KeyError as e:
         print(f"喵呜！数据中好像缺少了名为 '{e}' 的列，请检查Excel文件的列名！")
         traceback.print_exc()
    except Exception as e:
        print(f"喵呜！在绘图时发生了意料之外的错误：{e}")
        traceback.print_exc()

if __name__ == '__main__':
    # 为了让字体能正确显示中文（如果标题或图例需要中文）
    # plt.rcParams['font.sans-serif'] = ['SimHei']  # 或者其他支持中文的字体如 'Microsoft YaHei'
    # plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号
    
    plot_weekly_predictions_grid()