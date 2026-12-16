# 2_xianxing.py (或者主人喜欢的任何名字)

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error # 用于后续可能的评估
import joblib # 用于保存和加载模型/scaler (可选，但推荐)
import os # 用于检查文件是否存在

# --- 文件路径和重要的全局设定 ---
PROCESSED_EXCEL_PATH = 'problem2_processed.xlsx' # 上一步处理结果的Excel文件
TRAIN_SHEET_NAME = 'train'
TEST_SHEET_NAME = 'test'
OUTPUT_EXCEL_PATH = 'problem2_forecast_results.xlsx' # 保存最终预测结果的新Excel文件

# 模型和Scaler保存路径 (可选，但推荐)
MODEL_PATH = 'linear_regression_model.joblib'
SCALER_PATH = 'min_max_scaler.joblib'

# --- 特征工程和模型参数设定 (主人需要根据实际情况仔细设定这些！) ---
# 假设这是模型训练时最终确定的特征名称列表和顺序
# 这些特征名需要在特征工程步骤中被创建出来
FEATURE_NAMES_IN_ORDER = [
    'power_lag_1', 'power_lag_2', 'power_lag_3', 'power_lag_4', # 最近1小时
    'power_lag_96', # 1天前同一时刻
    'power_lag_192', # 2天前同一时刻
    'power_lag_672', # 1周前同一时刻
    'hour_sin', 'hour_cos', 
    'dayN_sin', 'dayN_cos',
    'dayofweek_sin', 'dayofweek_cos' # 假设加入了星期特征
]
# 根据上面的特征，确定我们实际用到的滞后项是哪些数字
# 例如，如果 'power_lag_1' 存在，那么1就在列表里
SPECIFIC_LAGS_USED = [1, 2, 3, 4, 96, 192, 672] # 与FEATURE_NAMES_IN_ORDER中的power_lag_x对应
MAX_LAG = max(SPECIFIC_LAGS_USED) if SPECIFIC_LAGS_USED else 0


def create_features(df, target_col_name='power_normalized', is_training=True):
    """
    为DataFrame创建滞后特征和时间特征。
    如果是训练，目标列 y 也会被创建（即当前的 target_col_name）。
    如果是为预测准备单步输入，则 target_col_name 不用于y。
    """
    print(f"喵~ 正在为数据打造特征积木块 (基于 '{target_col_name}')...")
    df_featured = df.copy()

    # a. 创建滞后特征
    # SPECIFIC_LAGS_USED 定义了我们要创建哪些滞后项
    for lag in SPECIFIC_LAGS_USED:
        df_featured[f'power_lag_{lag}'] = df_featured[target_col_name].shift(lag)

    # b. 创建时间特征
    # 确保索引是DatetimeIndex
    if not isinstance(df_featured.index, pd.DatetimeIndex):
        raise ValueError("喵呜！DataFrame的索引必须是DatetimeIndex才能创建时间特征！")
        
    df_featured['local_time_hour_of_day'] = df_featured.index.hour + df_featured.index.minute / 60.0
    df_featured['dateN'] = df_featured.index.dayofyear
    df_featured['dayofweek'] = df_featured.index.dayofweek # Monday=0, Sunday=6

    df_featured['hour_sin'] = np.sin(2 * np.pi * df_featured['local_time_hour_of_day'] / 24.0)
    df_featured['hour_cos'] = np.cos(2 * np.pi * df_featured['local_time_hour_of_day'] / 24.0)
    df_featured['dayN_sin'] = np.sin(2 * np.pi * df_featured['dateN'] / 365.25)
    df_featured['dayN_cos'] = np.cos(2 * np.pi * df_featured['dateN'] / 365.25)
    df_featured['dayofweek_sin'] = np.sin(2 * np.pi * df_featured['dayofweek'] / 7.0)
    df_featured['dayofweek_cos'] = np.cos(2 * np.pi * df_featured['dayofweek'] / 7.0)
    
    if is_training:
        # 定义目标变量 y (对于训练，y就是当前的 'power_normalized')
        df_featured['y_target'] = df_featured[target_col_name]
        # 清理因滞后产生的NaN值 (仅在训练和特征准备时)
        df_featured.dropna(inplace=True) #  确保所有特征行和目标行都有值
    
    # 确保所有在FEATURE_NAMES_IN_ORDER中的列都存在
    for col_name in FEATURE_NAMES_IN_ORDER:
        if col_name not in df_featured.columns:
            # 这是一个重要检查，如果模型训练的特征这里没生成，后面会出错
            raise KeyError(f"喵呜！特征工程后，期望的特征列 '{col_name}' 不存在！请检查 create_features 函数和 FEATURE_NAMES_IN_ORDER。")
            
    print("特征积木块打造完成！")
    return df_featured


def get_initial_history(df_train_power_normalized_col, 
                        test_period_start_time, 
                        max_lag_needed):
    """获取启动迭代预测所需的初始历史归一化功率序列。"""
    # (此函数与之前的版本类似，确保它能正确工作)
    history_end_time = test_period_start_time - pd.Timedelta(minutes=15)
    relevant_train_data = df_train_power_normalized_col[df_train_power_normalized_col.index <= history_end_time] # 使用 <= 以包含边界
    if len(relevant_train_data) < max_lag_needed:
        raise ValueError(f"喵呜！训练数据中在 {test_period_start_time} 之前的数据不足 {max_lag_needed} 条 ({len(relevant_train_data)}条)，无法提供足够的初始历史！")
    initial_history = relevant_train_data.iloc[-max_lag_needed:].tolist()
    return initial_history


def create_time_features_for_timestamp(timestamp):
    """为单个未来的时间戳计算所有定义好的时间特征。"""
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


def construct_feature_vector_for_step(current_power_history, 
                                      time_features_for_this_step,
                                      all_feature_names_ordered,
                                      specific_lags_indices):
    """根据当前功率历史和时间特征，构建模型所需的单行特征向量。"""
    # (此函数与之前的版本类似，确保它能正确工作)
    feature_dict = {}
    for lag_val in specific_lags_indices:
        feature_name = f'power_lag_{lag_val}'
        if feature_name in all_feature_names_ordered:
            if len(current_power_history) >= lag_val:
                feature_dict[feature_name] = current_power_history[-lag_val]
            else:
                raise ValueError(f"历史序列不够长，无法获取 {feature_name}")
    feature_dict.update(time_features_for_this_step)
    
    feature_vector_values = [feature_dict[name] for name in all_feature_names_ordered]
    return np.array(feature_vector_values).reshape(1, -1)


def perform_iterative_forecast_for_period(trained_model, 
                                          initial_power_history, 
                                          period_start_time, 
                                          num_steps_to_forecast,
                                          feature_names_ordered_list,
                                          max_lag_val,
                                          specific_lags_idx_list):
    """为一个特定的7天周期执行迭代预测。"""
    # (此函数与之前的版本类似，确保它能正确工作)
    predictions_normalized = []
    current_history = list(initial_power_history) 
    current_time = pd.Timestamp(period_start_time)
    
    print(f"喵~ 开始为周期 {period_start_time} 进行 {num_steps_to_forecast} 步迭代预测...")
    for i in range(num_steps_to_forecast):
        time_features = create_time_features_for_timestamp(current_time)
        feature_vector = construct_feature_vector_for_step(
            current_history,
            time_features,
            feature_names_ordered_list,
            specific_lags_idx_list
        )
        predicted_norm_power_step = trained_model.predict(feature_vector)[0]
        predictions_normalized.append(predicted_norm_power_step)
        
        current_history.pop(0)
        current_history.append(predicted_norm_power_step)
        current_time += pd.Timedelta(minutes=15)
        if (i + 1) % 96 == 0:
             print(f"  喵~ 已完成第 {(i + 1) // 96} 天的预测 (共{num_steps_to_forecast//96}天)...")
    print(f"周期 {period_start_time} 预测完成！")
    return predictions_normalized


def inverse_transform_predictions(predictions_norm_list, fitted_scaler):
    """将归一化的预测列表逆转换为原始尺度。"""
    predictions_2d = np.array(predictions_norm_list).reshape(-1, 1)
    predictions_actual_scale_2d = fitted_scaler.inverse_transform(predictions_2d)
    return predictions_actual_scale_2d.flatten().tolist()


# --- 主程序逻辑 ---
def main():
    """完整执行 问题二 的数据处理、模型训练、预测与保存流程"""
    try:
        # 1. 读取处理好的训练集和测试集数据
        print(f"喵~ 正在读取已处理的Excel文件: '{PROCESSED_EXCEL_PATH}'...")
        if not os.path.exists(PROCESSED_EXCEL_PATH):
            print(f"喵呜！重要提示！找不到上一步处理好的文件 '{PROCESSED_EXCEL_PATH}'。")
            print("这个脚本期望您已经运行了数据清洗和归一化，并将结果保存为该文件。")
            print("如果还没有，请先运行相应的预处理步骤哦！")
            return

        df_train_loaded = pd.read_excel(PROCESSED_EXCEL_PATH, sheet_name=TRAIN_SHEET_NAME)
        df_test_loaded = pd.read_excel(PROCESSED_EXCEL_PATH, sheet_name=TEST_SHEET_NAME)

        # 确保 'date' 列是 datetime 类型并设为索引
        for df_ in [df_train_loaded, df_test_loaded]:
            if 'date' not in df_.columns:
                raise KeyError("喵呜！'date' 列在Excel中找不到，请检查列名！")
            df_['date'] = pd.to_datetime(df_['date'])
            df_.set_index('date', inplace=True)
        
        print("训练集和测试集数据已载入并设置好时间索引。")
        print(f"原始训练集大小: {len(df_train_loaded)}, 原始测试集大小: {len(df_test_loaded)}")

        # 2. 特征工程 (在训练集上)
        # 我们需要 'power_normalized' 列进行滞后项创建和作为目标
        if 'power_normalized' not in df_train_loaded.columns:
            raise KeyError("喵呜！训练集中找不到 'power_normalized' 列，无法进行特征工程和训练！")
        
        df_train_featured = create_features(df_train_loaded, target_col_name='power_normalized', is_training=True)
        
        if df_train_featured.empty:
            print("喵呜！特征工程后训练数据为空，可能是滞后项设置过大或数据不足。程序中止。")
            return
            
        X_train = df_train_featured[FEATURE_NAMES_IN_ORDER]
        y_train = df_train_featured['y_target'] # 'y_target' 是 'power_normalized'

        # 3. 训练线性回归模型
        print("\n喵~ 开始训练线性回归模型...")
        linear_model = LinearRegression()
        linear_model.fit(X_train, y_train)
        print("线性回归模型训练完成！")
        # (可选) 保存模型
        joblib.dump(linear_model, MODEL_PATH)
        print(f"模型已保存到: {MODEL_PATH}")

        # 4. 拟合Scaler (在训练集的 'power_cleaned' 列上)
        #    我们假设 'power_cleaned' 列存在于 df_train_loaded 中，用于确定原始数据的范围
        if 'power_cleaned' not in df_train_loaded.columns:
            raise KeyError("喵呜！训练集中找不到 'power_cleaned' 列，无法拟合Scaler以进行逆转换！")
        
        scaler_to_fit = MinMaxScaler(feature_range=(0, 1))
        # Scaler 在 fit 时期望输入是2D的
        scaler_to_fit.fit(df_train_loaded[['power_cleaned']]) # 用清洗后、归一化前的数据范围来fit
        print("MinMaxScaler已在训练集的 'power_cleaned' 数据上拟合完成！")
        # (可选) 保存scaler
        joblib.dump(scaler_to_fit, SCALER_PATH)
        print(f"Scaler已保存到: {SCALER_PATH}")
        
        # --- 开始对测试集进行预测 ---
        df_test_predictions = df_test_loaded.copy() # 创建副本以添加预测列
        df_test_predictions['predicted_power_normalized'] = np.nan
        df_test_predictions['predicted_power_actual'] = np.nan

        # 识别测试周期
        time_diffs = df_test_predictions.index.to_series().diff()
        period_starts_indices = df_test_predictions.index[(time_diffs > pd.Timedelta(minutes=15)) | (time_diffs.isnull())]
        print(f"\n喵~ 在测试集中识别到 {len(period_starts_indices)} 个预测周期的开始点。")

        num_steps_per_period = 7 * 24 * 4

        for start_dt_of_period in period_starts_indices:
            print(f"\n--- 正在为从 {start_dt_of_period} 开始的7天周期进行预测 ---")
            
            initial_history_norm = get_initial_history(
                df_train_loaded['power_normalized'], # 用训练集的归一化功率作历史
                start_dt_of_period,
                MAX_LAG
            )
            
            if not initial_history_norm or len(initial_history_norm) < MAX_LAG:
                print(f"  喵呜！无法为 {start_dt_of_period} 获取足够的初始历史，跳过此周期。")
                continue

            normalized_preds_for_period = perform_iterative_forecast_for_period(
                linear_model, # 使用我们刚训练好的模型
                initial_history_norm,
                start_dt_of_period,
                num_steps_per_period,
                FEATURE_NAMES_IN_ORDER,
                MAX_LAG,
                SPECIFIC_LAGS_USED
            )
            
            # 确定这些预测对应的测试集中的时间戳范围
            target_timestamps_in_test = df_test_predictions.loc[start_dt_of_period : start_dt_of_period + pd.Timedelta(days=7) - pd.Timedelta(minutes=15)].index
            
            if len(normalized_preds_for_period) == len(target_timestamps_in_test):
                df_test_predictions.loc[target_timestamps_in_test, 'predicted_power_normalized'] = normalized_preds_for_period
                
                # 进行逆向归一化
                actual_scale_preds_for_period = inverse_transform_predictions(
                    normalized_preds_for_period, 
                    scaler_to_fit # 使用我们刚拟合的scaler
                )
                df_test_predictions.loc[target_timestamps_in_test, 'predicted_power_actual'] = actual_scale_preds_for_period
                print(f"  周期 {start_dt_of_period} 的预测已填充。")
            else:
                print(f"  喵呜！警告！周期 {start_dt_of_period} 的预测长度 ({len(normalized_preds_for_period)}) 与测试集中对应时段长度 ({len(target_timestamps_in_test)}) 不匹配！")

        # 保存包含预测结果的整个测试集（和原始训练集）到新的Excel文件
        print(f"\n喵~ 正在将预测结果保存到Excel文件: '{OUTPUT_EXCEL_PATH}'...")
        with pd.ExcelWriter(OUTPUT_EXCEL_PATH) as writer:
            df_train_loaded.reset_index().to_excel(writer, sheet_name=TRAIN_SHEET_NAME, index=False)
            df_test_predictions.reset_index().to_excel(writer, sheet_name=TEST_SHEET_NAME, index=False)
        print(f"预测结果已成功保存！主人快去看看 '{OUTPUT_EXCEL_PATH}' 吧！")

    except FileNotFoundError:
        print(f"喵呜！找不到Excel文件 '{PROCESSED_EXCEL_PATH}'，请确保它和脚本在同一目录，或者路径正确哦！")
    except KeyError as e:
         print(f"喵呜！DataFrame中好像缺少了名为 '{e}' 的列，请检查Excel文件中的列名，或者确保模型训练的特征都存在哦！")
         import traceback
         traceback.print_exc()
    except Exception as e:
        print(f"喵呜！发生了一个意料之外的错误：{e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()