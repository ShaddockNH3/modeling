# 所有数据的误差分析

import pandas as pd
import numpy as np
import traceback

# --- 文件路径和列名设定 ---
INPUT_EXCEL_PATH = 'results.xlsx'
INPUT_SHEET_NAME = 'all'
OUTPUT_EXCEL_PATH = 'error_all_results.xlsx'

ACTUAL_POWER_COL = 'Huang_E4102_kW'
CAPACITY_COL = 'P_install' # 作为公式中的 Ci
PREDICTION_COLUMNS = [
    'predicted_power_actual',          # 线性回归
    'predicted_power_actual_svr',      # SVR
    'predicted_power_actual_lstm_nwp', # LSTM
    'predicted_power_actual_tf_nwp',    # Transformer
    'predicted_power_actual_lstm_nwp_idw',
    'predicted_power_actual_lstm_nwp_LR',
    'predicted_power_actual_lstm_nwp_XG'
]
MODEL_NAMES = [ # 用于结果表中的列名
    'Linear Regression',
    'SVR',
    'LSTM (NWP)',
    'Transformer (NWP)',
    'LSTM(NWP,IDW)',
    'LSTM(NWP,LR)',
    'LSTM(NWP,XG)'
]

# 白昼判断阈值 (例如，实际功率大于0.01MW认为是白昼/正在发电)
DAYLIGHT_THRESHOLD_MW = 0.01 

# --- 误差计算函数 ---
def filter_daylight_and_valid_capacity(df, actual_col, pred_col, cap_col):
    """筛选白昼时段且容量有效的数据点"""
    # 确保容量列不为0或NaN，以避免除零错误
    valid_capacity_mask = (df[cap_col].notna()) & (df[cap_col] > 1e-6) # 容量大于一个极小正数
    daylight_mask = df[actual_col] > DAYLIGHT_THRESHOLD_MW
    
    final_mask = daylight_mask & valid_capacity_mask
    
    # 还需要确保预测值不是NaN
    valid_pred_mask = df[pred_col].notna()
    final_mask = final_mask & valid_pred_mask

    if not final_mask.any():
        print(f"喵呜！警告：在为模型 '{pred_col}' 筛选白昼和有效容量数据后，没有剩下任何数据点！")
        return pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=float), 0

    y_true = df.loc[final_mask, actual_col]
    y_pred = df.loc[final_mask, pred_col]
    capacity = df.loc[final_mask, cap_col]
    n_samples = len(y_true)
    
    return y_true, y_pred, capacity, n_samples

def calculate_e_rmse(y_true, y_pred, capacity, n_samples):
    if n_samples == 0: return np.nan
    # 确保 y_true, y_pred, capacity 索引对齐且长度一致 (filter_daylight已处理)
    normalized_errors_sq = ((y_true - y_pred) / capacity)**2
    return np.sqrt(normalized_errors_sq.sum() / n_samples) # PDF公式是先求和再除以n

def calculate_e_mae(y_true, y_pred, capacity, n_samples):
    if n_samples == 0: return np.nan
    normalized_absolute_errors = np.abs((y_true - y_pred) / capacity)
    return normalized_absolute_errors.sum() / n_samples

def calculate_e_me(y_true, y_pred, capacity, n_samples):
    if n_samples == 0: return np.nan
    normalized_errors = (y_true - y_pred) / capacity
    return normalized_errors.sum() / n_samples

def calculate_r(y_true, y_pred, n_samples):
    if n_samples < 2: return np.nan # 相关系数至少需要两个点
    # Pandas Series的 .corr() 方法可以直接计算皮尔逊相关系数
    return y_true.corr(y_pred)
    # 或者使用 NumPy: return np.corrcoef(y_true, y_pred)[0, 1]

def calculate_cr(e_rmse_normalized):
    if pd.isna(e_rmse_normalized): return np.nan
    return (1 - e_rmse_normalized) * 100.0

def calculate_qr(y_true, y_pred, capacity, n_samples, threshold=0.25):
    if n_samples == 0: return np.nan
    normalized_absolute_errors = np.abs((y_true - y_pred) / capacity)
    # B_i = np.where(normalized_absolute_errors < threshold, 1, 0)
    # return B_i.sum() / n_samples * 100.0
    # 使用 .sum() 而不是 np.mean() 再乘以100，因为B_i已经是0或1
    return (normalized_absolute_errors < threshold).sum() / n_samples * 100.0


# --- 主程序逻辑 ---
def main_calculate_errors():
    """读取数据，计算所有模型的误差指标，并保存结果"""
    try:
        print(f"喵~ 正在读取结果文件: '{INPUT_EXCEL_PATH}', 工作表: '{INPUT_SHEET_NAME}'...")
        df_results = pd.read_excel(INPUT_EXCEL_PATH, sheet_name=INPUT_SHEET_NAME)
        print("数据成功载入！")

        # 检查必要的列是否存在
        required_cols = [ACTUAL_POWER_COL, CAPACITY_COL] + PREDICTION_COLUMNS
        for col in required_cols:
            if col not in df_results.columns:
                raise KeyError(f"喵呜！数据中缺少必要的列: '{col}'！请检查Excel文件。")

        metrics_summary = {} # 用字典存储结果，方便转DataFrame

        for pred_col, model_name in zip(PREDICTION_COLUMNS, MODEL_NAMES):
            print(f"\n--- 正在为模型 '{model_name}' (列: '{pred_col}') 计算误差指标 ---")
            
            y_true_day, y_pred_day, capacity_day, n_day = filter_daylight_and_valid_capacity(
                df_results, ACTUAL_POWER_COL, pred_col, CAPACITY_COL
            )
            
            if n_day == 0:
                print(f"  喵呜！模型 '{model_name}' 在筛选后没有有效的白昼数据点，无法计算指标。")
                e_rmse_val, e_mae_val, e_me_val, r_val, cr_val, qr_val = (np.nan,) * 6
            else:
                print(f"  筛选出 {n_day} 个有效的白昼数据点进行计算。")
                e_rmse_val = calculate_e_rmse(y_true_day, y_pred_day, capacity_day, n_day)
                e_mae_val = calculate_e_mae(y_true_day, y_pred_day, capacity_day, n_day)
                e_me_val = calculate_e_me(y_true_day, y_pred_day, capacity_day, n_day)
                r_val = calculate_r(y_true_day, y_pred_day, n_day)
                cr_val = calculate_cr(e_rmse_val) # 使用上面算出的e_rmse
                qr_val = calculate_qr(y_true_day, y_pred_day, capacity_day, n_day)
            
            metrics_summary[model_name] = {
                '均方根误差 (E_rmse)': e_rmse_val,
                '平均绝对误差 (E_mae)': e_mae_val,
                '平均误差 (E_me)': e_me_val,
                '相关系数 (r)': r_val,
                '准确率 (C_R %)': cr_val,
                '合格率 (Q_R %)': qr_val
            }
            print(f"  模型 '{model_name}' 指标计算完成。")
            print(f"    E_rmse: {e_rmse_val:.4f}, E_mae: {e_mae_val:.4f}, E_me: {e_me_val:.4f}")
            print(f"    r: {r_val:.4f}, C_R: {cr_val:.2f}%, Q_R: {qr_val:.2f}%")


        # 将结果转换为DataFrame并保存
        df_metrics_summary = pd.DataFrame(metrics_summary)
        print("\n\n--- 所有模型误差指标汇总 ---")
        print(df_metrics_summary)

        df_metrics_summary.to_excel(OUTPUT_EXCEL_PATH, index=True)
        print(f"\n喵~ 误差指标汇总已成功保存到: '{OUTPUT_EXCEL_PATH}'！主人快去查收吧！")

    except FileNotFoundError:
        print(f"喵呜！找不到结果文件 '{INPUT_EXCEL_PATH}'，请检查文件名和路径哦！")
    except KeyError as e:
         print(f"喵呜！数据中好像缺少了名为 '{e}' 的列，请检查Excel文件的列名！")
         traceback.print_exc()
    except Exception as e:
        print(f"喵呜！在计算误差指标时发生了意料之外的错误：{e}")
        traceback.print_exc()

if __name__ == "__main__":
    main_calculate_errors()