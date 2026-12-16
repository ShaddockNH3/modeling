# test.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1. 导入检查
print("库导入完毕.")

# 2. numpy检查
arr = np.array([1, 2, 3, 4, 5])
mean_val = np.mean(arr)
print(f"numpy正常. 均值: {mean_val}")

# 3. pandas检查
df = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})
print("pandas正常.")
print(df.head())

# 4. sklearn检查
model = LinearRegression()
print("sklearn正常.")

# 5. matplotlib检查
x = np.linspace(0, 10, 100)
y = np.sin(x)

plt.figure()
plt.plot(x, y)
plt.grid(True)
plt.title("测试绘图") # 标题也改成中文

print("绘图中...")
plt.show()

print("环境测试通过.")