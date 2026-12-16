# 2_rnn_complete.py

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense, Input, Dropout
from sklearn.preprocessing import MinMaxScaler # 用于目标逆转换
import joblib # 用于保存和加载模型/scaler (可选)
import os
import time

# --- 文件路径和重要的全局设定 ---
PROCESSED_EXCEL_PATH = 'problem2_processed.xlsx'
TRAIN_SHEET_NAME = 'train'
TEST_SHEET_NAME = 'test'
OUTPUT_EXCEL_PATH = 'problem2_RNN_forecast_results.xlsx' # 保存RNN预测结果

# 模型和Scaler保存路径
RNN_MODEL_PATH = 'rnn_model.keras' # Keras模型推荐用 .keras 或 .h5 格式
TARGET_SCALER_RNN_PATH = 'target_min_max_scaler_for_rnn.joblib' # 目标scaler (应与之前一致)

# --- RNN模型参数设定 ---
N_TIMESTEPS = 96  # RNN回看的时间步长 (用过去多少个15分钟数据来预测下一个) - 例如96代表过去24小时
N_FEATURES = 1    # 我们只用power_normalized这1个特征作为序列输入
RNN_UNITS = 50    # RNN层中的神经元数量 (主人可以调整)
EPOCHS = 20       # 训练轮数 (主人可以根据收敛情况调整)
BATCH_SIZE = 32   # 每批训练的样本数

def create_sequences(data_series, n_timesteps):
    """
    将时间序列数据转换为RNN/LSTM等模型所需的 (样本数, 时间步长, 特征数) 格式。
    这里假设特征数是1 (仅功率值)。
    """
    X, y = [], []
    if len(data_series) <= n_timesteps:
        print(f"喵呜！数据太短啦（{len(data_series)}条），不够创建长度为{n_timesteps}的序列！")
        return np.array(X), np.array(y)
        
    for i in range(len(data_series) - n_timesteps):
        # 输入序列 (回看n_timesteps个点)
        X.append(data_series.iloc[i:(i + n_timesteps)].values)
        # 输出目标 (下一个点)
        y.append(data_series.iloc[i + n_timesteps])
    
    # 将X重塑为 (样本数, 时间步长, 特征数=1)
    return np.array(X).reshape(-1, n_timesteps, N_FEATURES), np.array(y)

def get_initial_history_rnn(df_train_power_normalized_col, 
                            test_period_start_time, 
                            n_timesteps_needed):
    """获取启动迭代预测所需的初始历史归一化功率序列。"""
    history_end_time = test_period_start_time - pd.Timedelta(minutes=15)
    relevant_train_data = df_train_power_normalized_col[df_train_power_normalized_col.index <= history_end_time]
    if len(relevant_train_data) < n_timesteps_needed:
        raise ValueError(f"喵呜！训练数据中在 {test_period_start_time} 之前的数据不足 {n_timesteps_needed} 条 ({len(relevant_train_data)}条)，无法提供足够的初始历史！")
    initial_history = relevant_train_data.iloc[-n_timesteps_needed:].tolist()
    return initial_history

def perform_iterative_forecast_for_period_rnn(trained_rnn_model, 
                                              initial_power_history_norm, # 长度为 N_TIMESTEPS
                                              num_steps_to_forecast):
    """为一个特定的7天周期执行RNN迭代预测。"""
    predictions_normalized = []
    current_sequence = np.array(initial_power_history_norm).reshape(1, N_TIMESTEPS, N_FEATURES) # 初始序列

    print(f"喵~ 开始为RNN进行 {num_steps_to_forecast} 步迭代预测...")
    for i in range(num_steps_to_forecast):
        # 1. 用当前序列预测下一个点
        predicted_norm_step = trained_rnn_model.predict(current_sequence, verbose=0)[0, 0]
        predictions_normalized.append(predicted_norm_step)
        
        # 2. 更新序列：去掉最老的一个点，加入最新的预测点
        # new_step_reshaped = np.array([[predicted_norm_step]]) # Shape (1,1,1)
        # current_sequence = np.append(current_sequence[:, 1:, :], new_step_reshaped.reshape(1,1,N_FEATURES), axis=1)
        
        # 更简单的更新方式 for (1, N_TIMESTEPS, 1)
        next_input_sequence_list = list(current_sequence.flatten())[1:] # 去掉第一个
        next_input_sequence_list.append(predicted_norm_step) # 加入新的
        current_sequence = np.array(next_input_sequence_list).reshape(1, N_TIMESTEPS, N_FEATURES)

        if (i + 1) % 96 == 0:
             print(f"  喵~ RNN已完成第 {(i + 1) // 96} 天的预测 (共{num_steps_to_forecast//96}天)...")
    print(f"RNN周期预测完成！")
    return predictions_normalized

def inverse_transform_predictions_rnn(predictions_norm_list, fitted_target_scaler):
    """将归一化的预测列表逆转换为原始尺度。"""
    predictions_2d = np.array(predictions_norm_list).reshape(-1, 1)
    predictions_actual_scale_2d = fitted_target_scaler.inverse_transform(predictions_2d)
    return predictions_actual_scale_2d.flatten().tolist()

# --- 主程序逻辑 ---
def main_rnn():
    """完整执行 RNN 的数据处理、模型训练、预测与保存流程"""
    try:
        # 1. 读取数据
        print(f"喵~ RNN流程：正在读取已处理的Excel文件: '{PROCESSED_EXCEL_PATH}'...")
        if not os.path.exists(PROCESSED_EXCEL_PATH):
            print(f"喵呜！重要提示！找不到 '{PROCESSED_EXCEL_PATH}'。请先运行数据清洗和归一化步骤。")
            return

        df_train_loaded = pd.read_excel(PROCESSED_EXCEL_PATH, sheet_name=TRAIN_SHEET_NAME)
        df_test_loaded = pd.read_excel(PROCESSED_EXCEL_PATH, sheet_name=TEST_SHEET_NAME)

        for df_ in [df_train_loaded, df_test_loaded]:
            if 'date' not in df_.columns: raise KeyError("'date'列不存在")
            df_['date'] = pd.to_datetime(df_['date'])
            df_.set_index('date', inplace=True)
        
        print("RNN流程：训练集和测试集数据已载入。")

        # 2. 为RNN准备训练数据 (X_train_rnn, y_train_rnn)
        if 'power_normalized' not in df_train_loaded.columns:
            raise KeyError("喵呜！训练集中找不到 'power_normalized' 列！")
        
        print(f"\n喵~ 正在从 'power_normalized' 列创建RNN的训练序列 (时间步长 N_TIMESTEPS={N_TIMESTEPS})...")
        X_train_rnn, y_train_rnn = create_sequences(df_train_loaded['power_normalized'], N_TIMESTEPS)
        
        if X_train_rnn.shape[0] == 0:
            print("喵呜！RNN训练数据序列创建失败，数据太少或时间步长设置不当。程序中止。")
            return
        print(f"RNN训练数据形状: X_train_rnn: {X_train_rnn.shape}, y_train_rnn: {y_train_rnn.shape}")

        # 3. 构建和训练RNN模型
        print("\n喵~ 开始构建和训练SimpleRNN模型...")
        rnn_model = Sequential([
            Input(shape=(N_TIMESTEPS, N_FEATURES)),
            SimpleRNN(RNN_UNITS, activation='tanh'), # relu
            Dropout(0.2), # 可以尝试加入Dropout防止过拟合
            Dense(1,activation='sigmoid') # 输出一个值
        ])
        rnn_model.compile(optimizer='adam', loss='mean_squared_error')
        print("RNN模型结构：")
        rnn_model.summary()
        
        start_time = time.time()
        rnn_model.fit(X_train_rnn, y_train_rnn, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=1)
        end_time = time.time()
        print(f"RNN模型训练完成！用时: {end_time - start_time:.2f} 秒。")
        rnn_model.save(RNN_MODEL_PATH) # 保存RNN模型
        print(f"RNN模型已保存到: {RNN_MODEL_PATH}")

        # 4. 准备用于目标逆转换的Scaler (MinMaxScaler)
        if 'power_cleaned' not in df_train_loaded.columns:
            raise KeyError("喵呜！训练集中找不到 'power_cleaned' 列，无法拟合目标逆转换的Scaler！")
        
        target_scaler = MinMaxScaler(feature_range=(0, 1))
        target_scaler.fit(df_train_loaded[['power_cleaned']])
        joblib.dump(target_scaler, TARGET_SCALER_RNN_PATH)
        print(f"目标逆转换的MinMaxScaler已在 'power_cleaned' 上拟合并保存到: {TARGET_SCALER_RNN_PATH}")
        
        # --- 开始对测试集进行预测 ---
        df_test_predictions_rnn = df_test_loaded.copy()
        df_test_predictions_rnn['predicted_power_normalized_rnn'] = np.nan
        df_test_predictions_rnn['predicted_power_actual_rnn'] = np.nan

        time_diffs = df_test_predictions_rnn.index.to_series().diff()
        period_starts_indices = df_test_predictions_rnn.index[(time_diffs > pd.Timedelta(minutes=15)) | (time_diffs.isnull())]
        print(f"\n喵~ RNN流程：在测试集中识别到 {len(period_starts_indices)} 个预测周期的开始点。")

        num_steps_per_period = 7 * 24 * 4

        for start_dt_of_period in period_starts_indices:
            print(f"\n--- RNN正在为从 {start_dt_of_period} 开始的7天周期进行预测 ---")
            
            initial_history_norm_rnn = get_initial_history_rnn(
                df_train_loaded['power_normalized'],
                start_dt_of_period,
                N_TIMESTEPS # RNN需要N_TIMESTEPS长度的历史
            )
            
            if not initial_history_norm_rnn or len(initial_history_norm_rnn) < N_TIMESTEPS:
                print(f"  喵呜！RNN无法为 {start_dt_of_period} 获取足够的初始历史，跳过此周期。")
                continue

            normalized_preds_for_period = perform_iterative_forecast_for_period_rnn(
                rnn_model,
                initial_history_norm_rnn,
                num_steps_per_period
            )
            
            target_timestamps_in_test = df_test_predictions_rnn.loc[start_dt_of_period : start_dt_of_period + pd.Timedelta(days=7) - pd.Timedelta(minutes=15)].index
            
            if len(normalized_preds_for_period) == len(target_timestamps_in_test):
                df_test_predictions_rnn.loc[target_timestamps_in_test, 'predicted_power_normalized_rnn'] = normalized_preds_for_period
                
                actual_scale_preds_for_period = inverse_transform_predictions_rnn(
                    normalized_preds_for_period, 
                    target_scaler
                )
                df_test_predictions_rnn.loc[target_timestamps_in_test, 'predicted_power_actual_rnn'] = actual_scale_preds_for_period
                print(f"  RNN周期 {start_dt_of_period} 的预测已填充。")
            else:
                print(f"  喵呜！RNN警告！周期 {start_dt_of_period} 的预测长度 ({len(normalized_preds_for_period)}) 与测试集中对应时段长度 ({len(target_timestamps_in_test)}) 不匹配！")

        # 保存结果
        print(f"\n喵~ RNN流程：正在将预测结果保存到Excel文件: '{OUTPUT_EXCEL_PATH}'...")
        with pd.ExcelWriter(OUTPUT_EXCEL_PATH) as writer:
            df_train_loaded.reset_index().to_excel(writer, sheet_name=TRAIN_SHEET_NAME, index=False)
            df_test_predictions_rnn.reset_index().to_excel(writer, sheet_name=TEST_SHEET_NAME, index=False)
        print(f"RNN预测结果已成功保存！主人快去看看 '{OUTPUT_EXCEL_PATH}' 吧！")

    except FileNotFoundError:
        print(f"喵呜！RNN流程：找不到Excel文件 '{PROCESSED_EXCEL_PATH}'。")
    except KeyError as e:
         print(f"喵呜！RNN流程：DataFrame中缺少列 '{e}'。")
         import traceback
         traceback.print_exc()
    except Exception as e:
        print(f"喵呜！RNN流程：发生意料之外的错误：{e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main_rnn()