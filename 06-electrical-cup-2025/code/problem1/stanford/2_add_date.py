import pandas as pd

# --- 请主人在这里替换成你的实际Excel文件名 ---
excel_file_path = 'testproblem1.xlsx' 

output_excel_path = 'testproblem1.xlsx' 

try:
    # 1. 读取Excel文件
    print(f"正在读取Excel文件: {excel_file_path}")
    df = pd.read_excel(excel_file_path) # 默认读取第一个sheet
    print("原始数据成功载入，DataFrame的前几行：")
    print(df.head())

    # 2. 确保 'date' 列是日期时间类型
    # Pandas 通常会自动识别，但如果格式特殊，可能需要 pd.to_datetime(df['date'], format='你的日期格式')
    # 从主人的例子 "2017/1/1 0:00" 来看，Pandas应该能自动识别
    # 我们强制转换一下，确保它是datetime对象，这样才能用 .dt 访问器
    print("\n正在将 'date' 列转换为日期时间格式...")
    df['date'] = pd.to_datetime(df['date'])
    print("'date' 列已成功转换为日期时间格式！")

    # 3. 根据 'date' 列计算并填充 'dateN' (一年中的第几天)
    # .dt.dayofyear 可以直接得到一年中的第几天
    print("\n正在根据 'date' 列计算并填充 'dateN'...")
    df['dateN'] = df['date'].dt.dayofyear
    print("'dateN' 列已成功填充！")

    # 4. 根据 'date' 列计算并填充 'local_time_hour_of_day'
    # 我们会把它计算成小数形式的小时，例如 0点15分是0.25，0点30分是0.5，0点45分是0.75
    print("\n正在根据 'date' 列计算并填充 'local_time_hour_of_day'...")
    df['local_time_hour_of_day'] = df['date'].dt.hour + df['date'].dt.minute / 60.0 + df['date'].dt.second / 3600.0
    print("'local_time_hour_of_day' 列已成功填充！")

    print("\n所有缺失值填充（或重新计算）完成！处理后的DataFrame前15行：")
    print(df.head(15)) # 显示前15行，看看我们示例中缺失的部分是不是补上了

    # 5. 将处理后的DataFrame保存到新的Excel文件
    df.to_excel(output_excel_path, index=False) # index=False 表示不把DataFrame的索引写入Excel
    print(f"\n处理完成的数据已保存到: {output_excel_path}，快去看看吧！")

except FileNotFoundError:
    print(f"找不到文件 '{excel_file_path}'，检查一下文件名和路径对不对呀？")
except KeyError as e:
    print(f"DataFrame中好像缺少了名为 '{e}' 的列，请检查Excel文件的列名哦！")
except Exception as e:
    print(f"发生了一个意料之外的错误：{e}")