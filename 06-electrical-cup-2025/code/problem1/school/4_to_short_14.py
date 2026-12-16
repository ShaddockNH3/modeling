import os
import pandas as pd

# --- 请在此处确认或修改文件名 ---
input_csv_path = '1_normalization_train.csv' 
if not os.path.exists(input_csv_path) and os.path.exists('testproblem1.csv'):
    input_csv_path = 'testproblem1.csv'  # 兼容仅有 testproblem1.csv 的情况
output_csv_path = 'daily_2pm_data.csv' # 新文件名，用于保存筛选结果

try:
    # 1. 读取CSV文件，并将'time'列解析为datetime对象
    print(f"正在读取文件: {input_csv_path}")
    # 假设 'time' 列是日期时间列
    _probe = pd.read_csv(input_csv_path, nrows=0)
    time_col = 'time' if 'time' in _probe.columns else ('date' if 'date' in _probe.columns else None)
    if time_col is None:
        raise ValueError("CSV 中缺少 time/date 时间列")
    df = pd.read_csv(input_csv_path, parse_dates=[time_col])
    if time_col != 'time':
        df = df.rename(columns={time_col: 'time'})
    print("原始数据成功载入，DataFrame的前几行：")
    print(df.head())
    print(f"原始数据共有 {len(df)} 行。")

    # 2. 将'time'列设置为DataFrame的索引，方便按时间操作
    # 如果 'time' 列已经是索引了，可以跳过这一步
    if 'time' in df.columns: # 检查 'time' 是否是列名，如果是才设置为索引
        df.set_index('time', inplace=True)
    elif not isinstance(df.index, pd.DatetimeIndex): # 如果不是列名，检查索引是否已经是DatetimeIndex
        # 如果索引不是DatetimeIndex，但我们期望它是，可能需要额外的转换步骤
        # 但通常 parse_dates 后直接 set_index 即可
        # 或者如果第一列是时间且没有列名，read_csv时可以用 index_col=0, parse_dates=True
        print("'time'列可能已经是索引了，或者需要请检查时间列的名称和状态。")
        # 为了代码能继续运行，我们假设df.index现在是DatetimeIndex
        if not isinstance(df.index, pd.DatetimeIndex):
             raise ValueError("DataFrame的索引不是日期时间类型，无法按小时筛选。请确保'time'列已正确解析并设为索引。")


    # 3. 筛选出索引中时间为上午9点整 (hour == 9, minute == 0, second == 0) 的数据
    # df.index.hour 会得到索引中每个时间点的小时部分
    # df.index.minute 会得到分钟部分
    # df.index.second 会得到秒部分
    print(f"\n正在筛选每天上午9:00:00的数据...")
    df_9am = df[(df.index.hour == 14) & (df.index.minute == 0) & (df.index.second == 0)].copy() 
    # 使用.copy()避免潜在的SettingWithCopyWarning

    print("筛选完成！每日9点数据的前几行：")
    print(df_9am.head())
    print(f"筛选后数据共有 {len(df_9am)} 行。")

    # 4. （可选）如果需要将'time'索引恢复为普通列
    df_9am.reset_index(inplace=True)
    print("\n将'time'索引用作列之后的数据前几行：")
    print(df_9am.head())

    # 5. 将处理后的数据保存到新的CSV文件
    df_9am.to_csv(output_csv_path, index=False)
    print(f"\n每日9点的数据已保存到: {output_csv_path}，快去看看。")

except FileNotFoundError:
    print(f"错误：找不到文件 '{input_csv_path}'，请检查文件名和路径。")
except KeyError as e:
     print(f"错误：DataFrame中好像缺少了名为 '{e}' 的列，请检查CSV文件的列名。特别是时间列是不是叫做 'time' 呀？")
except ValueError as e:
    print(f"错误：发生了一个错误：{e}")
except Exception as e:
    print(f"错误：发生了一个意料之外的错误：{e}")