# 3_svr.py (或者主人喜欢的任何名字)

import pandas as pd
import numpy as np
from sklearn.svm import SVR # 召唤SVR“宗师”！
from sklearn.preprocessing import MinMaxScaler, StandardScaler # MinMaxScaler用于目标逆转换，StandardScaler用于特征缩放
from sklearn.metrics import mean_squared_error # 用于后续可能的评估
import joblib # 用于保存和加载模型/scaler (可选，但推荐)
import os # 用于检查文件是否存在
import time # 用于计时SVR训练过程

# --- 文件路径和重要的全局设定 ---
PROCESSED_EXCEL_PATH = 'problem2_processed.xlsx' # 上一步处理结果的Excel文件
TRAIN_SHEET_NAME = 'train'
TEST_SHEET_NAME = 'test'
OUTPUT_EXCEL_PATH = 'problem2_SVR_forecast_results.xlsx' # 保存SVR预测结果的新Excel文件

# 模型和Scaler保存路径 (可选，但推荐)
SVR_MODEL_PATH = 'svr_model.joblib'
FEATURE_SCALER_SVR_PATH = 'feature_scaler_svr.joblib' # SVR输入特征的scaler
TARGET_SCALER_PATH = 'target_min_max_scaler.joblib' # 之前用于power_normalized的scaler (如果已保存)

# --- 特征工程和模型参数设定 (与线性回归部分保持一致，以便比较) ---
FEATURE_NAMES_IN_ORDER = [
    'power_lag_1', 'power_lag_2', 'power_lag_3', 'power_lag_4',
    'power_lag_96', 
    'power_lag_192', 
    'power_lag_672', 
    'hour_sin', 'hour_cos', 
    'dayN_sin', 'dayN_cos',
    'dayofweek_sin', 'dayofweek_cos'
]
SPECIFIC_LAGS_USED = [1, 2, 3, 4, 96, 192, 672]
MAX_LAG = max(SPECIFIC_LAGS_USED) if SPECIFIC_LAGS_USED else 0

# --- Helper Functions (与线性回归脚本中的类似，稍作调整或复用) ---

def create_features_svr(df, target_col_name_for_lags='power_normalized', is_training=True):
    """
    为DataFrame创建滞后特征和时间特征 (与线性回归的特征工程一致)。
    """
    print(f"喵~ 正在为SVR打造特征积木块 (基于 '{target_col_name_for_lags}')...")
    df_featured = df.copy()

    for lag in SPECIFIC_LAGS_USED:
        df_featured[f'power_lag_{lag}'] = df_featured[target_col_name_for_lags].shift(lag)

    if not isinstance(df_featured.index, pd.DatetimeIndex):
        raise ValueError("喵呜！DataFrame的索引必须是DatetimeIndex！")
        
    df_featured['local_time_hour_of_day'] = df_featured.index.hour + df_featured.index.minute / 60.0
    df_featured['dateN'] = df_featured.index.dayofyear
    df_featured['dayofweek'] = df_featured.index.dayofweek

    df_featured['hour_sin'] = np.sin(2 * np.pi * df_featured['local_time_hour_of_day'] / 24.0)
    df_featured['hour_cos'] = np.cos(2 * np.pi * df_featured['local_time_hour_of_day'] / 24.0)
    df_featured['dayN_sin'] = np.sin(2 * np.pi * df_featured['dateN'] / 365.25)
    df_featured['dayN_cos'] = np.cos(2 * np.pi * df_featured['dateN'] / 365.25)
    df_featured['dayofweek_sin'] = np.sin(2 * np.pi * df_featured['dayofweek'] / 7.0)
    df_featured['dayofweek_cos'] = np.cos(2 * np.pi * df_featured['dayofweek'] / 7.0)
    
    if is_training:
        df_featured['y_target'] = df_featured[target_col_name_for_lags]
        df_featured.dropna(inplace=True)
    
    for col_name in FEATURE_NAMES_IN_ORDER:
        if col_name not in df_featured.columns:
            raise KeyError(f"喵呜！特征工程后，期望的特征列 '{col_name}' 不存在！")
            
    print("SVR的特征积木块打造完成！")
    return df_featured

def get_initial_history_svr(df_train_power_normalized_col, 
                            test_period_start_time, 
                            max_lag_needed):
    """获取启动迭代预测所需的初始历史归一化功率序列。"""
    # (与线性回归版本相同)
    history_end_time = test_period_start_time - pd.Timedelta(minutes=15)
    relevant_train_data = df_train_power_normalized_col[df_train_power_normalized_col.index <= history_end_time]
    if len(relevant_train_data) < max_lag_needed:
        raise ValueError(f"喵呜！训练数据中在 {test_period_start_time} 之前的数据不足 {max_lag_needed} 条 ({len(relevant_train_data)}条)，无法提供足够的初始历史！")
    initial_history = relevant_train_data.iloc[-max_lag_needed:].tolist()
    return initial_history

def create_time_features_for_timestamp_svr(timestamp):
    """为单个未来的时间戳计算所有定义好的时间特征。"""
    # (与线性回归版本相同)
    features = {}
    local_time_hour = timestamp.hour + timestamp.minute / 60.0
    day_of_year = timestamp.dayofyear
    day_of_week = timestamp.dayofweek

    features['hour_sin'] = np.sin(2 * np.pi * local_time_hour / 24.0)
    features['hour_cos'] = np.cos(2 * np.pi * local_time_hour / 24.0)
    features['dayN_sin'] = np.sin(2 * np.pi * day_of_year / 365.25)
    features['dayN_cos'] = np.cos(2 * np.pi * day_of_year / 365.25)
    features['dayofweek_sin'] = np.sin(2 * np.pi * day_of_week / 7.0)
    features['dayofweek_cos'] = np.cos(2 * np.pi * day_of_week / 7.0)
    return features

def construct_feature_vector_for_step_svr(current_power_history, 
                                          time_features_for_this_step,
                                          all_feature_names_ordered,
                                          specific_lags_indices):
    """根据当前功率历史和时间特征，构建单行特征字典 (后续会转为DataFrame进行缩放)。"""
    # (与线性回归版本类似，但返回字典，方便后续构造成DataFrame)
    feature_dict = {}
    for lag_val in specific_lags_indices:
        feature_name = f'power_lag_{lag_val}'
        if feature_name in all_feature_names_ordered:
            if len(current_power_history) >= lag_val:
                feature_dict[feature_name] = current_power_history[-lag_val]
            else:
                raise ValueError(f"历史序列不够长，无法获取 {feature_name}")
    feature_dict.update(time_features_for_this_step)
    
    # 按顺序创建值列表
    feature_vector_values = [feature_dict[name] for name in all_feature_names_ordered]
    return np.array(feature_vector_values).reshape(1, -1) # 返回NumPy数组，预测时再包装


def perform_iterative_forecast_for_period_svr(trained_svr_model, 
                                              fitted_feature_scaler, # 新增：用于缩放预测时的输入特征
                                              initial_power_history, 
                                              period_start_time, 
                                              num_steps_to_forecast,
                                              feature_names_ordered_list,
                                              max_lag_val,
                                              specific_lags_idx_list):
    """为一个特定的7天周期执行SVR迭代预测。"""
    predictions_normalized = []
    current_history = list(initial_power_history) 
    current_time = pd.Timestamp(period_start_time)
    
    print(f"喵~ 开始为SVR周期 {period_start_time} 进行 {num_steps_to_forecast} 步迭代预测...")
    for i in range(num_steps_to_forecast):
        time_features = create_time_features_for_timestamp_svr(current_time)
        
        # 构建原始（未缩放的）特征向量
        raw_feature_vector_np = construct_feature_vector_for_step_svr(
            current_history,
            time_features,
            feature_names_ordered_list,
            specific_lags_idx_list
        )
        
        # 用feature_scaler缩放当前步的特征向量
        scaled_feature_vector = fitted_feature_scaler.transform(raw_feature_vector_np)
        
        predicted_norm_power_step = trained_svr_model.predict(scaled_feature_vector)[0]
        predictions_normalized.append(predicted_norm_power_step)
        
        current_history.pop(0)
        current_history.append(predicted_norm_power_step)
        current_time += pd.Timedelta(minutes=15)
        if (i + 1) % 96 == 0:
             print(f"  喵~ SVR已完成第 {(i + 1) // 96} 天的预测 (共{num_steps_to_forecast//96}天)...")
    print(f"SVR周期 {period_start_time} 预测完成！")
    return predictions_normalized

def inverse_transform_predictions_svr(predictions_norm_list, fitted_target_scaler):
    """将归一化的预测列表逆转换为原始尺度。"""
    # (与线性回归版本相同)
    predictions_2d = np.array(predictions_norm_list).reshape(-1, 1)
    predictions_actual_scale_2d = fitted_target_scaler.inverse_transform(predictions_2d)
    return predictions_actual_scale_2d.flatten().tolist()

# --- 主程序逻辑 ---
def main_svr():
    """完整执行 SVR 的数据处理、模型训练、预测与保存流程"""
    try:
        # 1. 读取数据
        print(f"喵~ SVR流程：正在读取已处理的Excel文件: '{PROCESSED_EXCEL_PATH}'...")
        if not os.path.exists(PROCESSED_EXCEL_PATH):
            print(f"喵呜！重要提示！找不到 '{PROCESSED_EXCEL_PATH}'。请先运行数据清洗和归一化步骤。")
            return

        df_train_loaded = pd.read_excel(PROCESSED_EXCEL_PATH, sheet_name=TRAIN_SHEET_NAME)
        df_test_loaded = pd.read_excel(PROCESSED_EXCEL_PATH, sheet_name=TEST_SHEET_NAME)

        for df_ in [df_train_loaded, df_test_loaded]:
            if 'date' not in df_.columns: raise KeyError("'date'列不存在")
            df_['date'] = pd.to_datetime(df_['date'])
            df_.set_index('date', inplace=True)
        
        print("SVR流程：训练集和测试集数据已载入。")

        # 2. 特征工程 (在训练集上)
        if 'power_normalized' not in df_train_loaded.columns:
            raise KeyError("喵呜！训练集中找不到 'power_normalized' 列！")
        
        df_train_featured = create_features_svr(df_train_loaded, target_col_name_for_lags='power_normalized', is_training=True)
        
        if df_train_featured.empty:
            print("喵呜！特征工程后SVR训练数据为空。程序中止。")
            return
            
        X_train = df_train_featured[FEATURE_NAMES_IN_ORDER]
        y_train = df_train_featured['y_target'] # 'y_target' 是 'power_normalized'

        # 3. 缩放SVR的输入特征 X_train
        print("\n喵~ 正在为SVR的输入特征进行标准化 (StandardScaler)...")
        feature_scaler = StandardScaler()
        X_train_scaled = feature_scaler.fit_transform(X_train)
        joblib.dump(feature_scaler, FEATURE_SCALER_SVR_PATH) # 保存特征scaler
        print(f"SVR输入特征的StandardScaler已拟合并保存到: {FEATURE_SCALER_SVR_PATH}")

        # 4. 训练SVR模型
        print("\n喵~ 开始训练SVR模型 (这可能需要一点时间哦)...")
        # 主人可以调整SVR的参数，比如kernel, C, gamma, epsilon
        # 常用的kernel是 'rbf'。C是正则化参数。gamma是RBF核的系数。
        svr_model = SVR(kernel='rbf', C=1.0, epsilon=0.1, gamma='scale') 
        start_time = time.time()
        svr_model.fit(X_train_scaled, y_train)
        end_time = time.time()
        print(f"SVR模型训练完成！用时: {end_time - start_time:.2f} 秒。")
        joblib.dump(svr_model, SVR_MODEL_PATH) # 保存SVR模型
        print(f"SVR模型已保存到: {SVR_MODEL_PATH}")

        # 5. 准备用于目标逆转换的Scaler (MinMaxScaler)
        # 这个scaler应该是在 'power_cleaned' 上拟合的
        if 'power_cleaned' not in df_train_loaded.columns:
            raise KeyError("喵呜！训练集中找不到 'power_cleaned' 列，无法拟合目标逆转换的Scaler！")
        
        target_scaler = MinMaxScaler(feature_range=(0, 1))
        target_scaler.fit(df_train_loaded[['power_cleaned']])
        joblib.dump(target_scaler, TARGET_SCALER_PATH) # 保存目标scaler
        print(f"目标逆转换的MinMaxScaler已在 'power_cleaned' 上拟合并保存到: {TARGET_SCALER_PATH}")
        
        # --- 开始对测试集进行预测 ---
        df_test_predictions_svr = df_test_loaded.copy()
        df_test_predictions_svr['predicted_power_normalized_svr'] = np.nan
        df_test_predictions_svr['predicted_power_actual_svr'] = np.nan

        time_diffs = df_test_predictions_svr.index.to_series().diff()
        period_starts_indices = df_test_predictions_svr.index[(time_diffs > pd.Timedelta(minutes=15)) | (time_diffs.isnull())]
        print(f"\n喵~ SVR流程：在测试集中识别到 {len(period_starts_indices)} 个预测周期的开始点。")

        num_steps_per_period = 7 * 24 * 4

        for start_dt_of_period in period_starts_indices:
            print(f"\n--- SVR正在为从 {start_dt_of_period} 开始的7天周期进行预测 ---")
            
            initial_history_norm = get_initial_history_svr(
                df_train_loaded['power_normalized'],
                start_dt_of_period,
                MAX_LAG
            )
            
            if not initial_history_norm or len(initial_history_norm) < MAX_LAG:
                print(f"  喵呜！SVR无法为 {start_dt_of_period} 获取足够的初始历史，跳过此周期。")
                continue

            normalized_preds_for_period = perform_iterative_forecast_for_period_svr(
                svr_model, # 使用训练好的SVR模型
                feature_scaler, # 使用拟合好的特征scaler
                initial_history_norm,
                start_dt_of_period,
                num_steps_per_period,
                FEATURE_NAMES_IN_ORDER,
                MAX_LAG,
                SPECIFIC_LAGS_USED
            )
            
            target_timestamps_in_test = df_test_predictions_svr.loc[start_dt_of_period : start_dt_of_period + pd.Timedelta(days=7) - pd.Timedelta(minutes=15)].index
            
            if len(normalized_preds_for_period) == len(target_timestamps_in_test):
                df_test_predictions_svr.loc[target_timestamps_in_test, 'predicted_power_normalized_svr'] = normalized_preds_for_period
                
                actual_scale_preds_for_period = inverse_transform_predictions_svr(
                    normalized_preds_for_period, 
                    target_scaler # 使用拟合好的目标scaler
                )
                df_test_predictions_svr.loc[target_timestamps_in_test, 'predicted_power_actual_svr'] = actual_scale_preds_for_period
                print(f"  SVR周期 {start_dt_of_period} 的预测已填充。")
            else:
                print(f"  喵呜！SVR警告！周期 {start_dt_of_period} 的预测长度与测试集中对应时段长度不匹配！")

        # 保存结果
        print(f"\n喵~ SVR流程：正在将预测结果保存到Excel文件: '{OUTPUT_EXCEL_PATH}'...")
        with pd.ExcelWriter(OUTPUT_EXCEL_PATH) as writer:
            df_train_loaded.reset_index().to_excel(writer, sheet_name=TRAIN_SHEET_NAME, index=False)
            df_test_predictions_svr.reset_index().to_excel(writer, sheet_name=TEST_SHEET_NAME, index=False)
        print(f"SVR预测结果已成功保存！主人快去看看 '{OUTPUT_EXCEL_PATH}' 吧！")

    except FileNotFoundError:
        print(f"喵呜！SVR流程：找不到Excel文件 '{PROCESSED_EXCEL_PATH}'。")
    except KeyError as e:
         print(f"喵呜！SVR流程：DataFrame中缺少列 '{e}'。")
         import traceback
         traceback.print_exc()
    except Exception as e:
        print(f"喵呜！SVR流程：发生意料之外的错误：{e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main_svr()