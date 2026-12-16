import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

# 二项分布参数
n = 50  # 试验次数
p = 0.5  # 成功概率
x = np.arange(0, n+1)
binom_pmf = stats.binom.pmf(x, n, p)

# 正态分布参数
mean = n * p
std_dev = np.sqrt(n * p * (1 - p))
x_norm = np.linspace(0, n, 100)
norm_pdf = stats.norm.pdf(x_norm, mean, std_dev)

# 绘制在同一个坐标系中
plt.figure(figsize=(8, 6))

# 二项分布
plt.bar(x, binom_pmf, width=0.6, color='skyblue', edgecolor='black', alpha=0.7, label='Binomial PMF')

# 正态分布
plt.plot(x_norm, norm_pdf, color='red', label='Normal PDF')


plt.xlabel('Value')
plt.ylabel('Probability')
plt.legend()
plt.show()