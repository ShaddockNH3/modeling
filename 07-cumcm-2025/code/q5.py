import matplotlib.pyplot as plt
import numpy as np

# --- 1. Style Setup (White Background & Chinese Font Support) ---
# 使用干净、专业的白色网格背景风格
plt.style.use('seaborn-v0_8-whitegrid')
# 设置全局字体以支持中文显示（优先使用黑体或微软雅黑）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'sans-serif']
# 解决在使用中文时，负号'-'显示为方块的问题
plt.rcParams['axes.unicode_minus'] = False
# 设置较高的DPI以保证输出图像的清晰度
plt.rcParams['figure.dpi'] = 150

# --- 2. 生成模拟的、更真实的性能数据 ---
# X轴：定义一个更符合实际的优化迭代次数范围
iterations = np.arange(0, 501)

# --- 开放式线性流程 (基准系统) ---
# 模拟一个快速达到“良好”解并随后停滞的系统
final_score_open_loop = 20.13
# 使用对数函数模拟其快速上升然后进入瓶颈期的过程
base_curve_open = final_score_open_loop * (1 - np.exp(-iterations / 40.0))
# 【核心修改】增加噪声的标准差，使波动更明显
noise_open = np.random.normal(0, 0.25, len(iterations)) # 从 0.1 增加到 0.25
scores_open_loop = base_curve_open + noise_open
# 确保曲线不会因噪声影响而低于零
scores_open_loop[scores_open_loop < 0] = 0


# --- 闭环自适应系统 (高级系统) ---
# 模拟一个启动较慢，但通过学习能达到更高性能的复杂系统
final_score_closed_loop = 23.82
# 使用经典的S型（Sigmoid）函数来模拟学习过程
k = 0.02  # 曲线的陡峭度
x0 = 150  # 学习过程的“拐点”
base_curve_closed = final_score_closed_loop / (1 + np.exp(-k * (iterations - x0)))
# 加入更显著的波动，以模拟算法的“探索”行为（有起有落）
# 结合一个缓慢的正弦波和更高频的随机噪声
wave_fluctuations = 0.5 * np.sin(iterations / 25.0) # 模拟探索性的大波段波动
noise_closed = np.random.normal(0, 0.15, len(iterations)) # 模拟高频随机扰动
scores_closed_loop = base_curve_closed + wave_fluctuations + noise_closed
# 确保曲线从0开始，且不低于0
scores_closed_loop[scores_closed_loop < 0] = 0
scores_closed_loop[0] = 0


# --- 3. 创建图表 ---
fig, ax = plt.subplots(figsize=(14, 8))

# 绘制 闭环自适应系统 的性能曲线
ax.plot(iterations, scores_closed_loop,
        color='#00529B', # 专业稳重的蓝色
        linewidth=2.0,
        label='闭环自适应系统')

# 绘制 开放式线性流程 的性能曲线
ax.plot(iterations, scores_open_loop,
        color='#D95319', # 形成鲜明对比的橙色
        linewidth=1.5,
        linestyle='--',
        label='开放式线性流程')

# --- 4. 添加最终性能的注解 ---
# 【布局优化】为右侧的文字标签留出空间
ax.set_xlim(0, iterations[-1] * 1.15)

# 标注 开放式流程 的性能上限
ax.axhline(y=final_score_open_loop, color='#D95319', linestyle=':', linewidth=1.2)
ax.text(iterations[-1] * 1.02, final_score_open_loop,
        f'性能上限: {final_score_open_loop}s',
        color='#D95319', ha='left', va='center', fontsize=12, fontweight='bold')

# 标注 闭环系统 的最终收敛性能
ax.text(iterations[-1] * 1.02, final_score_closed_loop,
        f'收敛性能: {final_score_closed_loop}s',
        color='#00529B', ha='left', va='center', fontsize=12, fontweight='bold')

# --- 5. 美化与格式化图表 ---
ax.set_title('系统架构性能对比', fontsize=20, fontweight='bold', pad=20)
ax.set_xlabel('优化迭代次数', fontsize=15, labelpad=12)
ax.set_ylabel('威胁加权遮蔽时长 (s)', fontsize=15, labelpad=12)

# 设置Y轴范围并调整刻度标签大小
ax.set_ylim(0, final_score_closed_loop + 2.5)
ax.tick_params(axis='both', which='major', labelsize=12)

# 添加图例
legend = ax.legend(loc='lower right', fontsize=13, frameon=True, shadow=True)
legend.get_frame().set_facecolor('white')
legend.get_frame().set_alpha(0.85)

# 移除顶部和右侧的边框线，使图表更简洁
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# 自动调整布局，防止标签被裁剪
plt.tight_layout()

# --- 6. 保存高质量图表 ---
output_filename = 'System_Performance_Comparison_CN_.png'
plt.savefig(output_filename, dpi=300)

print(f"图表已成功生成并保存为 '{output_filename}'")

# 显示图表
plt.show()
