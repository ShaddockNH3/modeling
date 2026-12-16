import pandas as pd

csv_file_path = '2017_pv_raw.csv' 
output_csv_path = '2017_pv_15min.csv'

try:
    # 1. 读取CSV文件，并将'Date'列解析为datetime对象
    print(f"正在读取文件: {csv_file_path}")
    df = pd.read_csv(csv_file_path, parse_dates=['Date'])
    print("原始数据成功载入，DataFrame的前几行：")
    print(df.head())
    print(f"原始数据共有 {len(df)} 行。")

    # 2. 将'Date'列设置为DataFrame的索引，方便按时间操作
    df.set_index('Date', inplace=True)

    # 3. 定义我们想要保留的分钟数
    minutes_to_keep = [0, 15, 30, 45]

    # 4. 根据分钟数筛选DataFrame
    # df.index.minute可以获取索引中每个时间点的分钟部分
    # .isin(minutes_to_keep)会返回一个布尔序列，标记哪些行的分钟数在我们的目标列表中
    print(f"\n正在筛选分钟为 {minutes_to_keep} 的数据...")
    df_15min_filtered = df[df.index.minute.isin(minutes_to_keep)].copy() # 使用.copy()避免潜在的SettingWithCopyWarning

    print("筛选完成！筛选后的15分钟间隔数据前几行：")
    print(df_15min_filtered.head())
    print(f"筛选后数据共有 {len(df_15min_filtered)} 行。")

    # 5. 如果需要将'Date'索引恢复为普通列
    df_15min_filtered.reset_index(inplace=True)
    print("\n将'Date'索引用作列之后的数据前几行：")
    print(df_15min_filtered.head())

    # 6. 将处理后的数据保存到新的CSV文件
    df_15min_filtered.to_csv(output_csv_path, index=False)
    print(f"\n处理完成的数据已保存到: {output_csv_path}，快去看看吧！")

except FileNotFoundError:
    print(f"找不到文件 '{csv_file_path}'，检查一下文件名和路径对不对呀？")
except Exception as e:
    print(f"发生了一个意料之外的错误：{e}")