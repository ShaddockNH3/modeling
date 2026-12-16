# 3_transformer_nwp_complete_v1.py

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model # 使用函数式API构建Transformer
from tensorflow.keras.layers import Input, Dense, Dropout, LayerNormalization, MultiHeadAttention, GlobalAveragePooling1D, Embedding, Add
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler
import joblib
import os
import time
import traceback

# --- 文件路径和重要的全局设定 ---
DRIVE_BASE_PATH = '/content/drive/MyDrive/elect_cup_2025/' 

POWER_DATA_EXCEL_PATH = os.path.join(DRIVE_BASE_PATH, 'problem3_all.xlsx')
POWER_TRAIN_SHEET_INPUT = 'train'
POWER_VAL_SHEET_INPUT = 'val' 
POWER_TEST_SHEET_INPUT = 'test'

WEATHER_DATA_EXCEL_PATH = os.path.join(DRIVE_BASE_PATH, 'normalized_weather_data.xlsx')
WEATHER_HOURLY_SHEET = '1h_normalized' 
WEATHER_DAILY_SHEET = '1d_normalized'  

OUTPUT_EXCEL_PATH = os.path.join(DRIVE_BASE_PATH, 'problem3_Transformer_NWP_forecast_results_v1.xlsx')

TRANSFORMER_MODEL_PATH = os.path.join(DRIVE_BASE_PATH, 'transformer_nwp_model_v1.keras')
TARGET_SCALER_TRANSFORMER_NWP_PATH = os.path.join(DRIVE_BASE_PATH, 'target_min_max_scaler_for_transformer_nwp_v1.joblib')

# --- Transformer及训练参数设定 ---
N_TIMESTEPS = 96      # Transformer回看的时间步长 (Encoder序列长度)
# N_FEATURES 将在数据准备后动态确定
EPOCHS = 50           # 训练轮数 (Transformer可能需要更多轮次或更仔细的调优)
BATCH_SIZE = 64       
VALIDATION_SPLIT_RATIO = None # 因为我们现在使用独立的val sheet

# Transformer spécifiques parameters
D_MODEL = 64          # Transformer的内部维度 (Embedding dimension)
NUM_HEADS = 4         # 多头注意力机制的头数
FF_DIM = 128          # FeedForward网络内部维度
NUM_TRANSFORMER_BLOCKS = 2 # Transformer Encoder层数
DROPOUT_RATE = 0.15   # Dropout比例

# --- 要从天气数据中选取的特征列 (与LSTM版本保持一致) ---
HOURLY_WEATHER_FEATURES_TO_USE = [
    'global_tilted_irradiance_instant', 'direct_normal_irradiance_instant',
    'temperature_2m', 'cloud_cover', 'wind_speed_10m',
]
DAILY_WEATHER_FEATURES_TO_USE = [
    'sunshine_duration', 'precipitation_hours',
    'wind_speed_10m_mean', 'cloud_cover_mean'
]

# --- Helper Functions (大部分可以从之前的LSTM v5版本复用或稍作修改) ---

def clean_column_names_tf(df, prefix=""): # 使用新名避免与旧脚本函数冲突
    df_cleaned = df.copy() 
    new_cols_map = {}
    for col in df_cleaned.columns:
        name_part = str(col).split(' (')[0] 
        cleaned_name = name_part.replace(' ', '_').replace('/', '_per_').replace('.', '').replace('°', 'deg')
        if prefix: new_cols_map[str(col)] = f"{prefix}_{cleaned_name}"
        else: new_cols_map[str(col)] = cleaned_name
    df_cleaned.rename(columns=new_cols_map, inplace=True)
    return df_cleaned

def load_and_prepare_data_tf(): # 使用新名
    print("喵~ Transformer流程：开始加载和准备数据...")
    # (此函数逻辑与之前的 load_and_prepare_data_v5 基本一致，确保返回三个DataFrame和特征列表)
    # ... (省略详细代码，假设它正确加载、合并、创建时间特征，并返回 df_train, df_val, df_test, feature_list)
    # 确保函数名为 load_and_prepare_data_tf 并在主函数中调用
    # 粘贴之前的 load_and_prepare_data_v5 并重命名为 load_and_prepare_data_tf
    # 注意：HOURLY_WEATHER_FEATURES_TO_USE 和 DAILY_WEATHER_FEATURES_TO_USE 定义在全局
    # clean_column_names_v3 也需要重命名或确保可用

    print("喵~ Transformer流程：开始加载和准备数据...")
    if not os.path.exists(POWER_DATA_EXCEL_PATH):
        raise FileNotFoundError(f"找不到功率数据文件 '{POWER_DATA_EXCEL_PATH}'！")
    if not os.path.exists(WEATHER_DATA_EXCEL_PATH):
        raise FileNotFoundError(f"找不到天气数据文件 '{WEATHER_DATA_EXCEL_PATH}'！")

    df_train_power = pd.read_excel(POWER_DATA_EXCEL_PATH, sheet_name=POWER_TRAIN_SHEET_INPUT)
    df_val_power = pd.read_excel(POWER_DATA_EXCEL_PATH, sheet_name=POWER_VAL_SHEET_INPUT)
    df_test_power = pd.read_excel(POWER_DATA_EXCEL_PATH, sheet_name=POWER_TEST_SHEET_INPUT)

    for df_p, name in [(df_train_power, "训练功率"), (df_val_power, "验证功率"), (df_test_power, "测试功率")]:
        if 'date' not in df_p.columns: raise KeyError(f"'{name}'数据中找不到 'date' 列！")
        df_p['date'] = pd.to_datetime(df_p['date'])
        df_p.set_index('date', inplace=True)
        for col in ['local_time_hour_of_day', 'dateN', 'dayofweek']:
            if col not in df_p.columns:
                if col == 'local_time_hour_of_day': df_p[col] = df_p.index.hour + df_p.index.minute / 60.0
                elif col == 'dateN': df_p[col] = df_p.index.dayofyear
                elif col == 'dayofweek': df_p[col] = df_p.index.dayofweek
    
    xls_weather = pd.ExcelFile(WEATHER_DATA_EXCEL_PATH)
    df_weather_h_orig = pd.read_excel(xls_weather, sheet_name=WEATHER_HOURLY_SHEET)
    df_weather_d_orig = pd.read_excel(xls_weather, sheet_name=WEATHER_DAILY_SHEET)

    for df_w_orig, name_w in [(df_weather_h_orig, "小时天气"), (df_weather_d_orig, "每日天气")]:
        if 'time' not in df_w_orig.columns: raise KeyError(f"'{name_w}'数据中找不到 'time' 列！")
        df_w_orig['time'] = pd.to_datetime(df_w_orig['time'])
        df_w_orig.set_index('time', inplace=True)
    
    df_weather_h = clean_column_names_tf(df_weather_h_orig, prefix="h") # 使用新函数名
    df_weather_d = clean_column_names_tf(df_weather_d_orig, prefix="d") # 使用新函数名
    
    hourly_features_final_names = [f"h_{str(col).split(' (')[0].replace(' ', '_').replace('/', '_per_').replace('.', '').replace('°', 'deg')}" for col in HOURLY_WEATHER_FEATURES_TO_USE]
    daily_features_final_names = [f"d_{str(col).split(' (')[0].replace(' ', '_').replace('/', '_per_').replace('.', '').replace('°', 'deg')}" for col in DAILY_WEATHER_FEATURES_TO_USE]
    
    results_final = []
    for df_power_current, name_dataset in [(df_train_power, "训练集"), (df_val_power, "验证集"), (df_test_power, "测试集")]:
        df_merged = df_power_current.copy()
        df_merged = df_merged.sort_index() 
        if not isinstance(df_merged.index, pd.DatetimeIndex): df_merged.index = pd.to_datetime(df_merged.index)

        df_weather_h_to_merge = df_weather_h.sort_index()
        if not isinstance(df_weather_h_to_merge.index, pd.DatetimeIndex): df_weather_h_to_merge.index = pd.to_datetime(df_weather_h_to_merge.index)
        hourly_cols_present = [col for col in hourly_features_final_names if col in df_weather_h_to_merge.columns]
        if hourly_cols_present:
             df_merged = pd.merge_asof(df_merged, df_weather_h_to_merge[hourly_cols_present], 
                                      left_index=True, right_index=True, direction='backward', tolerance=pd.Timedelta(hours=2))
        else:
            for col_name in hourly_features_final_names:
                if col_name not in df_merged.columns: df_merged[col_name] = np.nan

        df_weather_d_to_merge = df_weather_d.sort_index()
        if not isinstance(df_weather_d_to_merge.index, pd.DatetimeIndex): df_weather_d_to_merge.index = pd.to_datetime(df_weather_d_to_merge.index)
        df_weather_d_with_date = df_weather_d_to_merge.copy()
        df_weather_d_with_date['date_only_merge_key'] = df_weather_d_with_date.index.normalize()
        df_merged_reset = df_merged.reset_index()
        df_merged_reset['date_only_merge_key'] = pd.to_datetime(df_merged_reset['date']).dt.normalize()
        daily_cols_present = [col for col in daily_features_final_names if col in df_weather_d_with_date.columns]
        if daily_cols_present:
            df_merged_reset = pd.merge(df_merged_reset, df_weather_d_with_date[daily_cols_present + ['date_only_merge_key']],
                                     on='date_only_merge_key', how='left', suffixes=('', '_daily_drop'))
            cols_to_drop_daily = [col for col in df_merged_reset.columns if '_daily_drop' in col]
            if cols_to_drop_daily: df_merged_reset.drop(columns=cols_to_drop_daily, inplace=True)
        else:
            for col_name in daily_features_final_names:
                if col_name not in df_merged_reset.columns: df_merged_reset[col_name] = np.nan
        if 'date_only_merge_key' in df_merged_reset.columns: df_merged_reset.drop(columns=['date_only_merge_key'], inplace=True)
        df_merged = df_merged_reset.set_index('date').sort_index()
        
        df_merged['hour_sin'] = np.sin(2 * np.pi * df_merged['local_time_hour_of_day'] / 24.0)
        df_merged['hour_cos'] = np.cos(2 * np.pi * df_merged['local_time_hour_of_day'] / 24.0)
        df_merged['dayN_sin'] = np.sin(2 * np.pi * df_merged['dateN'] / 365.25)
        df_merged['dayN_cos'] = np.cos(2 * np.pi * df_merged['dateN'] / 365.25)
        df_merged['dayofweek_sin'] = np.sin(2 * np.pi * df_merged['dayofweek'] / 7.0)
        df_merged['dayofweek_cos'] = np.cos(2 * np.pi * df_merged['dayofweek'] / 7.0)
        results_final.append(df_merged)
        
    df_train_final, df_val_final, df_test_final = results_final[0], results_final[1], results_final[2]
    
    base_tf_features = ['power_normalized']
    weather_time_tf_features_list = [col for col in hourly_features_final_names if col in df_train_final.columns] + \
                                     [col for col in daily_features_final_names if col in df_train_final.columns] + \
                                     ['hour_sin', 'hour_cos', 'dayN_sin', 'dayN_cos', 'dayofweek_sin', 'dayofweek_cos']
    seen_tf_features = set(base_tf_features)
    unique_weather_time_tf = []
    for f_col in weather_time_tf_features_list:
        if f_col not in seen_tf_features: unique_weather_time_tf.append(f_col); seen_tf_features.add(f_col)
    final_feature_columns_for_tf = base_tf_features + unique_weather_time_tf

    for df_check in [df_train_final, df_val_final, df_test_final]:
        for col_final in final_feature_columns_for_tf:
            if col_final not in df_check.columns: df_check[col_final] = 0 
    print(f"Transformer流程：最终用于序列的特征列 ({len(final_feature_columns_for_tf)}个): {final_feature_columns_for_tf}")
    return df_train_final, df_val_final, df_test_final, final_feature_columns_for_tf

def create_sequences_tf(df_with_features, target_col_name, feature_cols_for_sequence, n_timesteps): # 使用新名
    # (与之前的 create_sequences_nwp_v2 逻辑一致)
    print(f"喵~ Transformer流程：正在创建序列，回看: {n_timesteps}, 特征: {feature_cols_for_sequence}")
    X, y = [], []
    missing_cols_in_df = [col for col in feature_cols_for_sequence if col not in df_with_features.columns]
    if missing_cols_in_df: raise KeyError(f"创建序列时，以下特征列在DataFrame中找不到: {missing_cols_in_df}")
    if target_col_name not in df_with_features.columns: raise KeyError(f"目标列 '{target_col_name}' 在DataFrame中找不到！")
    data_values = df_with_features[feature_cols_for_sequence].values 
    target_values = df_with_features[target_col_name].values
    if len(data_values) <= n_timesteps:
        print(f"数据太短 ({len(data_values)}条)，无法创建长度为{n_timesteps}的序列！")
        return np.array(X), np.array(y)
    for i in range(len(data_values) - n_timesteps):
        X.append(data_values[i:(i + n_timesteps), :])
        y.append(target_values[i + n_timesteps])    
    return np.array(X), np.array(y)

def get_initial_history_tf(df_train_all_features, test_period_start_time, n_timesteps_needed, feature_cols_for_sequence): # 使用新名
    # (与之前的 get_initial_history_nwp_v2 逻辑一致)
    if not isinstance(df_train_all_features.index, pd.DatetimeIndex):
        raise TypeError("get_initial_history_tf 需要 df_train_all_features 的索引是 DatetimeIndex！")
    history_end_time = test_period_start_time - pd.Timedelta(minutes=15)
    relevant_train_data = df_train_all_features[df_train_all_features.index <= history_end_time] 
    if len(relevant_train_data) < n_timesteps_needed:
        raise ValueError(f"训练数据不足以提供 {n_timesteps_needed} 条初始历史 (仅找到 {len(relevant_train_data)} 条在 {test_period_start_time} 之前)。")
    missing_cols_in_hist_df = [col for col in feature_cols_for_sequence if col not in relevant_train_data.columns]
    if missing_cols_in_hist_df:
        raise KeyError(f"获取初始历史时，以下特征列在relevant_train_data中找不到: {missing_cols_in_hist_df}")
    initial_history_df_slice = relevant_train_data[feature_cols_for_sequence].iloc[-n_timesteps_needed:]
    return initial_history_df_slice.values

def perform_iterative_forecast_for_period_tf( # 使用新名
                                              trained_tf_model, initial_history_features_array, 
                                              num_steps_to_forecast, df_test_for_future_nwp_lookup, 
                                              period_start_time_for_nwp, power_col_idx_in_features_list, 
                                              all_feature_names_for_sequence_list):
    # (与之前的 perform_iterative_forecast_for_period_lstm_nwp_v2 逻辑一致)
    predictions_normalized = []
    current_sequence_features = initial_history_features_array.copy() 
    current_time_for_prediction = pd.Timestamp(period_start_time_for_nwp)
    N_ACTUAL_FEATURES_TF = current_sequence_features.shape[1]

    print(f"喵~ Transformer流程：开始为进行 {num_steps_to_forecast} 步迭代预测，从 {current_time_for_prediction} 开始...")
    for i in range(num_steps_to_forecast):
        model_input = current_sequence_features.reshape(1, N_TIMESTEPS, N_ACTUAL_FEATURES_TF)
        predicted_norm_power_step = trained_tf_model.predict(model_input, verbose=0)[0, 0]
        predictions_normalized.append(predicted_norm_power_step)
        
        if i < num_steps_to_forecast - 1:
            next_sequence_start_features = current_sequence_features[1:, :].copy()
            next_actual_timestamp_for_features = current_time_for_prediction + pd.Timedelta(minutes=15)
            try:
                future_features_for_step_series = df_test_for_future_nwp_lookup.loc[next_actual_timestamp_for_features, all_feature_names_for_sequence_list]
                future_features_for_step = future_features_for_step_series.values.copy()
                future_features_for_step[power_col_idx_in_features_list] = predicted_norm_power_step
                new_last_step_features = future_features_for_step
            except KeyError: 
                new_last_step_features = current_sequence_features[-1, :].copy()
                new_last_step_features[power_col_idx_in_features_list] = predicted_norm_power_step
            current_sequence_features = np.vstack((next_sequence_start_features, new_last_step_features.reshape(1, N_ACTUAL_FEATURES_TF)))
            current_time_for_prediction = next_actual_timestamp_for_features
        if (i + 1) % 96 == 0: print(f"  喵~ Transformer已完成第 {(i + 1) // 96} 天的预测...")
    print(f"Transformer周期预测完成！")
    return predictions_normalized

def inverse_transform_predictions_tf(predictions_norm_list, fitted_target_scaler): # 使用新名
    # (与之前的 inverse_transform_predictions_v2 逻辑一致)
    if not predictions_norm_list: return []
    predictions_2d = np.array(predictions_norm_list).reshape(-1, 1)
    if not hasattr(fitted_target_scaler, 'data_min_'):
        raise ValueError("喵呜！用于逆转换的Scaler还没有被拟合过！")
    predictions_actual_scale_2d = fitted_target_scaler.inverse_transform(predictions_2d)
    return predictions_actual_scale_2d.flatten().tolist()


# --- Transformer 模型构建函数 ---
def positional_encoding(length, depth):
    depth = depth / 2
    positions = np.arange(length)[:, np.newaxis]    # (seq, 1)
    depths = np.arange(depth)[np.newaxis, :] / depth # (1, depth)
    angle_rates = 1 / (10000**depths)               # (1, depth)
    angle_rads = positions * angle_rates            # (pos, depth)
    pos_encoding = np.concatenate([np.sin(angle_rads), np.cos(angle_rads)], axis=-1)
    return tf.cast(pos_encoding, dtype=tf.float32)

class PositionalEmbedding(tf.keras.layers.Layer):
    def __init__(self, vocab_size_if_any, d_model, sequence_length): # vocab_size_if_any not used for numerical
        super().__init__()
        self.d_model = d_model
        # For numerical features, we often use a Dense layer as a linear projection
        self.embedding = Dense(d_model, activation=None) # No vocab_size needed
        self.pos_encoding = positional_encoding(length=sequence_length, depth=d_model)

    def call(self, x):
        length = tf.shape(x)[1] # sequence length (N_TIMESTEPS)
        x = self.embedding(x) # (batch, seq_len, d_model)
        # This factor sets the relative importance of "word" versus "position" embeddings.
        x *= tf.math.sqrt(tf.cast(self.d_model, tf.float32))
        x = x + self.pos_encoding[tf.newaxis, :length, :] # Add positional encoding
        return x

def transformer_encoder_block(d_model, num_heads, ff_dim, dropout_rate=0.1):
    inputs = Input(shape=(None, d_model)) # (batch_size, sequence_length, d_model)
    
    # Multi-Head Self-Attention
    attention = MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout_rate)(inputs, inputs, inputs) # Query, Value, Key are the same
    attention = Dropout(dropout_rate)(attention)
    attention = LayerNormalization(epsilon=1e-6)(inputs + attention) # Add & Norm (Residual connection)
    
    # Feed Forward Network
    outputs = Dense(ff_dim, activation="relu")(attention)
    outputs = Dense(d_model)(outputs)
    outputs = Dropout(dropout_rate)(outputs)
    outputs = LayerNormalization(epsilon=1e-6)(attention + outputs) # Add & Norm
    
    return Model(inputs=inputs, outputs=outputs)

def build_transformer_model(input_shape_timesteps, input_shape_features, 
                            d_model, num_heads, ff_dim, num_transformer_blocks, dropout_rate):
    """构建一个基于Encoder的Transformer模型用于单步预测"""
    inputs = Input(shape=(input_shape_timesteps, input_shape_features)) # (N_TIMESTEPS, N_FEATURES_ACTUAL)
    
    # 1. Embedding + Positional Encoding
    # For numerical multivariate time series, use a Dense layer to project features to d_model
    # then add positional encoding.
    x = Dense(d_model, activation=None)(inputs) # Project N_FEATURES_ACTUAL to d_model
    
    # Create and add positional encoding
    # We need a custom layer or function to add positional encoding if not using Embedding layer directly
    # For simplicity, we can add it directly if we compute it matching batch and seq_len
    # A simpler PositionalEmbedding layer is used above.
    # This assumes numerical inputs are already appropriately scaled.
    # We'll use a simplified approach: Dense projection then add positional encoding created separately.
    
    # Adding positional encoding (simpler way for direct numerical input)
    seq_len = input_shape_timesteps
    pos_encoding_tf = positional_encoding(length=seq_len, depth=d_model)
    x = x + pos_encoding_tf # Broadcasting might work if pos_encoding matches shape or is (seq_len, d_model)

    x = Dropout(dropout_rate)(x)
    
    # 2. Transformer Encoder Blocks
    for _ in range(num_transformer_blocks):
        # We can't directly reuse the Model instance from transformer_encoder_block in Sequential easily.
        # Instead, build it functionally.
        # Multi-Head Self-Attention
        attn_output = MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout_rate)(x, x, x)
        # attn_output = Dropout(dropout_rate)(attn_output) # MHA already has dropout
        x = LayerNormalization(epsilon=1e-6)(x + attn_output) # Add & Norm
        
        # Feed Forward Network
        ffn_output = Dense(ff_dim, activation="relu")(x)
        ffn_output = Dense(d_model)(ffn_output)
        ffn_output = Dropout(dropout_rate)(ffn_output)
        x = LayerNormalization(epsilon=1e-6)(x + ffn_output) # Add & Norm
        
    # 3. Output Layer
    # GlobalAveragePooling1D reduces the sequence dimension
    x = GlobalAveragePooling1D(data_format="channels_last")(x) # (batch_size, d_model)
    x = Dropout(dropout_rate)(x)
    outputs = Dense(1, activation="sigmoid")(x) # Predict next single step, scaled to [0,1]
    
    model = Model(inputs=inputs, outputs=outputs)
    return model


# --- 主程序逻辑 ---
def main_transformer_nwp(): # 版本号更新
    """完整执行 Transformer+NWP 的数据处理、模型训练、预测与保存流程"""
    try:
        df_train_final, df_val_final, df_test_final, final_feature_columns_for_tf = load_and_prepare_data_tf()
        
        power_normalized_idx = final_feature_columns_for_tf.index('power_normalized')
        N_FEATURES_ACTUAL = len(final_feature_columns_for_tf)

        print(f"\n喵~ Transformer流程：正在创建训练和验证序列 (时间步长 N_TIMESTEPS={N_TIMESTEPS})...")
        X_train_tf, y_train_tf = create_sequences_tf(df_train_final.fillna(0), 
                                                          target_col_name='power_normalized',
                                                          feature_cols_for_sequence=final_feature_columns_for_tf,
                                                          n_timesteps=N_TIMESTEPS)
        X_val_tf, y_val_tf = create_sequences_tf(df_val_final.fillna(0),
                                                        target_col_name='power_normalized',
                                                        feature_cols_for_sequence=final_feature_columns_for_tf,
                                                        n_timesteps=N_TIMESTEPS)

        if X_train_tf.shape[0] == 0 or X_val_tf.shape[0] == 0 :
            print("喵呜！Transformer训练或验证数据序列创建失败。程序中止。")
            return
        print(f"Transformer训练数据形状: X: {X_train_tf.shape}, y: {y_train_tf.shape}")
        print(f"Transformer验证数据形状: X: {X_val_tf.shape}, y: {y_val_tf.shape}")

        print("\n喵~ Transformer流程：开始构建和训练Transformer模型...")
        transformer_model = build_transformer_model(
            input_shape_timesteps=N_TIMESTEPS, 
            input_shape_features=N_FEATURES_ACTUAL,
            d_model=D_MODEL, 
            num_heads=NUM_HEADS, 
            ff_dim=FF_DIM, 
            num_transformer_blocks=NUM_TRANSFORMER_BLOCKS,
            dropout_rate=DROPOUT_RATE
        )
        transformer_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0), # Added clipnorm
                                  loss='mean_squared_error',
                                  metrics=[tf.keras.metrics.RootMeanSquaredError(name='rmse')])
        print("Transformer模型结构：")
        transformer_model.summary()
        
        early_stopping = EarlyStopping(monitor='val_rmse', patience=10, restore_best_weights=True, verbose=1) # Monitor val_rmse
        reduce_lr = ReduceLROnPlateau(monitor='val_rmse', factor=0.2, patience=5, min_lr=0.00001, verbose=1) # Monitor val_rmse
        
        start_time = time.time()
        print(f"开始训练Transformer模型，共 {EPOCHS} 轮...")
        history = transformer_model.fit(X_train_tf, y_train_tf, 
                                 epochs=EPOCHS, 
                                 batch_size=BATCH_SIZE, 
                                 validation_data=(X_val_tf, y_val_tf), 
                                 callbacks=[early_stopping, reduce_lr], 
                                 verbose=1, shuffle=True)
        end_time = time.time()
        print(f"Transformer模型训练完成！用时: {end_time - start_time:.2f} 秒。")
        transformer_model.save(TRANSFORMER_MODEL_PATH)
        print(f"Transformer模型已保存到: {TRANSFORMER_MODEL_PATH}")

        df_train_power_for_scaler = pd.read_excel(POWER_DATA_EXCEL_PATH, sheet_name=POWER_TRAIN_SHEET_INPUT)
        if 'power_cleaned' not in df_train_power_for_scaler.columns:
            raise KeyError("喵呜！用于Scaler的原始训练功率数据中找不到 'power_cleaned' 列！")
        
        target_scaler = MinMaxScaler(feature_range=(0, 1))
        target_scaler.fit(df_train_power_for_scaler[['power_cleaned']].dropna())
        joblib.dump(target_scaler, TARGET_SCALER_TRANSFORMER_NWP_PATH)
        print(f"目标逆转换的MinMaxScaler已在 'power_cleaned' 上拟合并保存到: {TARGET_SCALER_TRANSFORMER_NWP_PATH}")
        
        df_test_predictions_tf = df_test_final.copy()
        df_test_predictions_tf[final_feature_columns_for_tf] = df_test_predictions_tf[final_feature_columns_for_tf].fillna(0)
        df_test_predictions_tf['predicted_power_normalized_tf_nwp'] = np.nan
        df_test_predictions_tf['predicted_power_actual_tf_nwp'] = np.nan

        df_test_sorted = df_test_predictions_tf.sort_index()
        if not isinstance(df_test_sorted.index, pd.DatetimeIndex):
            if 'date' in df_test_sorted.columns: 
                df_test_sorted['date'] = pd.to_datetime(df_test_sorted['date'])
                df_test_sorted = df_test_sorted.set_index('date').sort_index()
            else: raise TypeError("测试集索引在识别周期前不是日期时间类型，且找不到'date'列！")
        
        time_diffs = df_test_sorted.index.to_series().diff() 
        is_new_period_start_mask = time_diffs.isnull() | (time_diffs > pd.Timedelta(minutes=15))
        period_starts_indices = df_test_sorted.index[is_new_period_start_mask]
        
        print(f"\n喵~ Transformer流程：在测试集中识别到 {len(period_starts_indices)} 个预测周期的开始点。")
        if not period_starts_indices.empty: print(period_starts_indices)

        num_steps_per_period = 7 * 24 * 4

        for start_dt_of_period in period_starts_indices:
            print(f"\n--- Transformer+NWP正在为从 {start_dt_of_period} 开始的7天周期进行预测 ---")
            try:
                initial_history_features = get_initial_history_tf(
                    df_train_final.fillna(0), start_dt_of_period,
                    N_TIMESTEPS, final_feature_columns_for_tf
                )
            except ValueError as e: print(f"  {e} 跳过此周期。"); continue
            
            df_test_current_period_lookup = df_test_sorted[df_test_sorted.index >= start_dt_of_period]
            if df_test_current_period_lookup.empty:
                 print(f"喵呜！测试集中找不到 {start_dt_of_period} 之后的数据。跳过此周期。"); continue

            normalized_preds_for_period = perform_iterative_forecast_for_period_tf(
                transformer_model, initial_history_features, num_steps_per_period,
                df_test_current_period_lookup, start_dt_of_period, 
                power_normalized_idx, final_feature_columns_for_tf
            )
            
            current_period_end_time = start_dt_of_period + pd.Timedelta(days=7) - pd.Timedelta(minutes=15)
            target_timestamps_in_test_period = df_test_sorted.loc[start_dt_of_period : current_period_end_time].index
            
            actual_pred_len = len(normalized_preds_for_period)
            target_ts_len = len(target_timestamps_in_test_period)

            if actual_pred_len == 0 and target_ts_len > 0 :
                print(f"喵呜！周期 {start_dt_of_period} 没有生成预测值，但期望有 {target_ts_len} 个。"); continue
            if actual_pred_len == 0 and target_ts_len == 0:
                print(f"喵~ 周期 {start_dt_of_period} 目标时段为空，跳过填充。"); continue
            if actual_pred_len > target_ts_len:
                normalized_preds_for_period = normalized_preds_for_period[:target_ts_len]
            elif actual_pred_len < target_ts_len:
                target_timestamps_in_test_period = target_timestamps_in_test_period[:actual_pred_len]

            if not target_timestamps_in_test_period.empty and actual_pred_len > 0 :
                df_test_predictions_tf.loc[target_timestamps_in_test_period, 'predicted_power_normalized_tf_nwp'] = normalized_preds_for_period
                actual_scale_preds_for_period = inverse_transform_predictions_tf(
                    normalized_preds_for_period, target_scaler
                )
                df_test_predictions_tf.loc[target_timestamps_in_test_period, 'predicted_power_actual_tf_nwp'] = actual_scale_preds_for_period
                print(f"  Transformer+NWP周期 {start_dt_of_period} 的预测已填充。")
            else:
                 print(f"  喵呜！周期 {start_dt_of_period} 预测结果为空或在测试集中找不到对应的目标时间戳。")

        print(f"\n喵~ Transformer流程：正在将预测结果保存到Excel文件: '{OUTPUT_EXCEL_PATH}'...")
        with pd.ExcelWriter(OUTPUT_EXCEL_PATH) as writer:
            df_train_final.reset_index().to_excel(writer, sheet_name=POWER_TRAIN_SHEET_INPUT, index=False) # 使用输入表名作参考
            df_val_final.reset_index().to_excel(writer, sheet_name=POWER_VAL_SHEET_INPUT, index=False) # 保存处理后的验证集
            df_test_predictions_tf.reset_index().to_excel(writer, sheet_name=POWER_TEST_SHEET_INPUT, index=False)
        print(f"Transformer+NWP预测结果已成功保存！主人快去看看 '{OUTPUT_EXCEL_PATH}' 吧！")

    except FileNotFoundError as e:
        print(f"喵呜！Transformer流程：找不到Excel文件 '{e.filename}'。")
    except KeyError as e:
         print(f"喵呜！Transformer流程：DataFrame中缺少列 '{e}'。")
         traceback.print_exc()
    except Exception as e:
        print(f"喵呜！Transformer流程：发生意料之外的错误：{e}")
        traceback.print_exc()

if __name__ == "__main__":
    main_transformer_nwp()