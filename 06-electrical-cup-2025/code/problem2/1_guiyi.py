import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# --- 文件路径和参数设定 ---
input_excel_path = 'problem2_all.xlsx'
input_sheet_name = 'train'
output_excel_path = 'problem2_processed.xlsx'
output_train_sheet_name = 'train'
output_test_sheet_name = 'test'

# 清洗参数
# 夜间功率阈值，例如装机容量的0.1% (如果P_install单位是kW, Huang_E4102_kW也是kW, 301000kW -> 301kW)
# 或者一个小的绝对值，比如0.001 (如果功率单位是MW)
# 假设主人的 P_install 是 W，Huang_E4102_kW 是 kW。我们需要统一单位或小心处理。
# 从数据看 Huang_E4102_kW 在0.几的量级，P_install是301000，推测P_install单位是W，而Huang_E4102_kW单位是kW。
# 我们先假设 Huang_E4102_kW 和 P_install 将被转换为一致的单位（例如kW）进行比较。
# 为了代码的普适性，我们假设 P_install 也是kW，或者在调用时已转换。
# 这里用一个小的绝对阈值作为示例
NIGHT_POWER_THRESHOLD_KW = 0.1 # 夜间功率大于0.1kW就认为是异常 (假设功率单位是kW)
SOLAR_ALTITUDE_THRESHOLD_DEG = 2.0 # 太阳高度角小于等于2度认为是夜晚

def clean_power_data_specific(df, power_col='Huang_E4102_kW', 
                              p_install_col='P_install', 
                              solar_altitude_col='alpha_s_deg',
                              min_power_val=0.0):
    """
    根据提供的数据列名清理功率数据。
    假设 P_install 和 power_col 的单位已经对齐以便比较。
    """
    print(f"喵~ 开始为 '{power_col}' 列进行异常点清理...")
    if power_col not in df.columns:
        raise KeyError(f"喵呜！功率列 '{power_col}' 在DataFrame中找不到！")
    if p_install_col not in df.columns:
        raise KeyError(f"喵呜！装机容量列 '{p_install_col}' 在DataFrame中找不到！")
    if solar_altitude_col not in df.columns:
        raise KeyError(f"喵呜！太阳高度角列 '{solar_altitude_col}' 在DataFrame中找不到！")

    cleaned_power = df[power_col].copy()
    p_install_values = df[p_install_col]

    # 规则1: 功率值限幅到 [min_power_val, P_install]
    # 注意单位！如果 P_install 是 W (如301000W), 而 Huang_E4102_kW 是 kW (如-0.08kW),
    # 需要先将 P_install 转换为 kW: P_install_kW = P_install / 1000
    # 假设主人会确保单位一致，或者在这里加入转换逻辑。
    # 为了演示，我们假设 P_install 已经是kW单位了，或者 Huang_E4102_kW 乘以了1000变成W
    # 按照用户数据示例，P_install=301000, Huang_E4102_kW=-0.08...
    # 假设P_install是W, Huang_E4102_kW是kW。 我们将P_install转kW
    p_install_kw = p_install_values / 1000.0 
    
    print(f"  应用限幅：最小值为 {min_power_val} kW，最大值为装机容量（kW）...")
    cleaned_power = cleaned_power.clip(lower=min_power_val, upper=p_install_kw, axis=0)
    print(f"  功率值已限制在 [{min_power_val}, P_install_kW] 范围内。")
        
    # 规则2: 清理夜间异常发电 (基于太阳高度角)
    print(f"  正在根据太阳高度角 '{solar_altitude_col}' 清理夜间异常发电 (阈值 > {NIGHT_POWER_THRESHOLD_KW} kW)...")
    is_night = df[solar_altitude_col] <= SOLAR_ALTITUDE_THRESHOLD_DEG
    
    # 使用 .loc 进行条件赋值更安全
    cleaned_power.loc[is_night & (cleaned_power > NIGHT_POWER_THRESHOLD_KW)] = min_power_val 
    # 或者 cleaned_power.loc[is_night] = np.minimum(cleaned_power.loc[is_night], NIGHT_POWER_THRESHOLD_KW)
    # 后者会将夜间所有功率限制在阈值以下，包括负值（如果min_power_val设为更低的话）
    # 但由于第一步已经clip(lower=0)，所以这里夜间大于阈值的直接设为0（或min_power_val）是合理的。

    print(f"'{power_col}' 列异常点清理完成！喵~")
    return cleaned_power

try:
    # 1. 读取Excel文件的 "train" sheet
    print(f"喵~ 正在读取Excel文件: '{input_excel_path}' 的 '{input_sheet_name}' 工作表...")
    df_train_orig = pd.read_excel(input_excel_path, sheet_name=input_sheet_name)
    print("原始 'train' 数据成功载入，DataFrame的前几行：")
    print(df_train_orig.head())

    # 2. 将 'date' 列转换为datetime对象并设为索引
    if 'date' not in df_train_orig.columns:
        raise KeyError("喵呜！'date' 列在Excel中找不到，请检查列名！")
    df_train_orig['date'] = pd.to_datetime(df_train_orig['date'])
    df_train_orig.set_index('date', inplace=True)
    print("\n'date' 列已设为索引。")

    # 3. 数据清洗
    # 确保 P_install 和 Huang_E4102_kW 列存在
    # 假设 'alpha_s_deg' 列也已经存在于df_train_orig中 (如问题1计算后得到)
    # 如果没有，主人需要先运行问题1的计算或确保该列存在
    required_cols_for_cleaning = ['Huang_E4102_kW', 'P_install', 'alpha_s_deg']
    for col in required_cols_for_cleaning:
        if col not in df_train_orig.columns:
            raise KeyError(f"喵呜！进行数据清洗所需的列 '{col}' 在DataFrame中找不到！请确保它存在。")
            
    df_train_orig['power_cleaned'] = clean_power_data_specific(
        df_train_orig,
        power_col='Huang_E4102_kW',
        p_install_col='P_install',
        solar_altitude_col='alpha_s_deg'
    )
    print("\n数据清洗完成，查看带有 'power_cleaned' 列的数据前几行：")
    print(df_train_orig.head())

    # 4. 划分训练集和测试集
    # 测试集：第2、5、8、11个月的最后一周数据
    print("\n喵~ 正在划分训练集和测试集...")
    test_mask = pd.Series(False, index=df_train_orig.index)
    for month_num in [2, 5, 8, 11]:
        # 获取该月的所有数据
        month_data = df_train_orig[df_train_orig.index.month == month_num]
        if not month_data.empty:
            # 获取该月的最后一天
            last_day_of_month = month_data.index.max().normalize() # 取到天，时间设为00:00:00
            # 定义最后一周的开始时间 (最后一天往前推6天，形成7天周期)
            start_of_last_week = last_day_of_month - pd.Timedelta(days=6)
            
            # 标记这个月内，从start_of_last_week到last_day_of_month（包含）的数据
            # 注意时间戳比较要小心，确保比较的是日期部分或者包含时间
            # last_day_of_month_end_of_day = last_day_of_month + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
            
            # test_mask_month = (month_data.index >= start_of_last_week) & (month_data.index <= last_day_of_month_end_of_day)
            # 更简单的：取该月最后7天的所有数据点
            last_7_days_mask_month = (month_data.index.day >= month_data.index.days_in_month - 6)

            test_mask.loc[month_data[last_7_days_mask_month].index] = True

    df_test = df_train_orig[test_mask].copy() # 使用 .copy()
    df_train = df_train_orig[~test_mask].copy() # 使用 .copy()

    print(f"训练集大小: {len(df_train)} 行, 测试集大小: {len(df_test)} 行。")
    if len(df_train) == 0 or len(df_test) == 0:
        print("喵呜！警告！训练集或测试集为空，请检查划分逻辑和数据范围！")
    else:
        print("测试集前几行：")
        print(df_test.head())

    # 5. Min-Max 规范化 (在训练集上fit，然后transform训练集和测试集)
    scaler = MinMaxScaler(feature_range=(0, 1))
    
    # 拟合训练集的 'power_cleaned' 列
    # Scaler期望输入是2D的，所以用双中括号选取列
    scaler.fit(df_train[['power_cleaned']])
    
    # 转换训练集和测试集
    df_train['power_normalized'] = scaler.transform(df_train[['power_cleaned']])
    df_test['power_normalized'] = scaler.transform(df_test[['power_cleaned']])
    
    print("\nMin-Max规范化完成！")
    print("规范化后的训练集前几行 ('power_cleaned' 和 'power_normalized')：")
    print(df_train[['power_cleaned', 'power_normalized']].head())
    print("规范化后的测试集前几行 ('power_cleaned' 和 'power_normalized')：")
    print(df_test[['power_cleaned', 'power_normalized']].head())

    # 6. 保存到新的Excel文件，包含 "train" 和 "test" 两个sheet
    print(f"\n喵~ 正在将处理后的数据保存到Excel文件: '{output_excel_path}'...")
    with pd.ExcelWriter(output_excel_path) as writer:
        # 在保存前，可以把索引（原来的date列）变回普通列，如果需要的话
        df_train.reset_index().to_excel(writer, sheet_name=output_train_sheet_name, index=False)
        df_test.reset_index().to_excel(writer, sheet_name=output_test_sheet_name, index=False)
    print(f"数据已成功保存到 '{output_excel_path}' 的 '{output_train_sheet_name}' 和 '{output_test_sheet_name}' 工作表中！主人快去看看吧！")

except FileNotFoundError:
    print(f"喵呜！找不到文件 '{input_excel_path}'，主人快检查一下文件名和路径对不对呀？")
except KeyError as e:
     print(f"喵呜！DataFrame中好像缺少了名为 '{e}' 的列，请检查Excel文件的列名哦！")
except Exception as e:
    print(f"喵呜！发生了一个意料之外的错误：{e}")