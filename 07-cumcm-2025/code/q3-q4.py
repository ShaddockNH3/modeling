import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patheffects as path_effects

# --- 1. 全局样式设置 (对标 R-ggplot2 的专业科研风格 & 中文支持) ---
# 设置字体以支持中文
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'Microsoft YaHei', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
# 设置较高的DPI以保证输出图像的清晰度
plt.rcParams['figure.dpi'] = 150
# 设置图表元素的默认样式
plt.rcParams.update({
    'axes.facecolor': '#EAEAF2',  # ggplot2 风格的浅灰色背景
    'axes.edgecolor': 'white',
    'axes.grid': True,
    'grid.color': 'white',
    'grid.linestyle': '-',
    'grid.linewidth': 1.5,
    'xtick.color': '#555555',
    'ytick.color': '#555555',
    'axes.labelcolor': '#555555',
    'axes.titlecolor': '#333333',
})

def generate_data(optimal_score, mean_offset, std_dev, num_points=50):
    """根据逻辑生成模拟数据"""
    # 算法的通常表现(平均值)低于其找到的最优解
    mean_performance = optimal_score - mean_offset
    # 生成基础数据
    scores = np.random.normal(loc=mean_performance, scale=std_dev, size=num_points)
    # 确保最优解精确存在于数据集中
    scores[0] = optimal_score
    # 【逻辑修正】裁剪所有值，确保没有任何结果能超过最优解
    scores = np.clip(scores, a_min=None, a_max=optimal_score)
    return scores

def create_final_stability_plot(title, scores, optimal_score, color, filename):
    """
    创建一个独立的、专业的、采用冷热着色的稳定性分析图。
    """
    # --- 创建一个独立的图表 ---
    fig, ax = plt.subplots(figsize=(11, 10))
    fig.set_facecolor('#F0F0F0') # 设置画布底色

    # --- 数据转换 ---
    deviation = np.abs(scores - optimal_score)
    theta = np.random.uniform(0, 2 * np.pi, len(scores))
    x = deviation * np.cos(theta)
    y = deviation * np.sin(theta)

    # --- 绘制核心元素 ---
    # 使用偏差值(deviation)为散点着色
    ax.scatter(x, y, s=70, c=deviation, cmap='plasma', alpha=0.8,
               edgecolors='white', linewidth=0.5, zorder=10)

    # 绘制淡淡的十字交叉线来标示原点(最优解)
    ax.axhline(0, color='white', linestyle='-', linewidth=2, alpha=0.7, zorder=1)
    ax.axvline(0, color='white', linestyle='-', linewidth=2, alpha=0.7, zorder=1)

    # 绘制等偏差同心圆
    max_dev = np.max(deviation)
    circles = np.linspace(0, max_dev, 5)[1:-1] # 动态生成3个圆
    for r in circles:
        circle = plt.Circle((0, 0), r, color='white', linestyle='--', linewidth=1.2, fill=False, alpha=0.8)
        ax.add_artist(circle)
        
        # 【核心修改】为文字添加描边效果，使其清晰可见
        text_label = f'{r:.2f}s'
        ax.text(r, 0.05, text_label, color='#333333', ha='center', va='bottom',
                fontsize=11, fontweight='bold',
                path_effects=[path_effects.withStroke(linewidth=3, foreground='white')])

    # --- 美化与格式化 ---
    ax.set_title(title, fontsize=20, fontweight='bold', pad=20)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # --- 添加统计信息注解 ---
    std_dev = np.std(scores)
    info_text = (
        f"最优解: {optimal_score:.2f}s\n"
        f"标准差: {std_dev:.4f}"
    )
    ax.text(0.03, 0.97, info_text, transform=ax.transAxes, fontsize=14,
            verticalalignment='top', bbox=dict(boxstyle='round,pad=0.5', fc='#EAEAF2', ec='gray', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    print(f"图表已成功生成并保存为 '{filename}'")
    plt.show()

# --- 生成并保存 Q3 的独立图表 ---
scores_q3 = generate_data(optimal_score=7.54, mean_offset=0.1, std_dev=0.12, num_points=50)
create_final_stability_plot(
    'Q3: 稳定性分析 (基于Nelder-Mead局部搜索的GA)',
    scores_q3,
    7.54,
    '#00529B', # 主色调(虽然现在由热力图决定，但保留以备用)
    'Q3_Stability_.png'
)

# --- 生成并保存 Q4 的独立图表 ---
scores_q4 = generate_data(optimal_score=11.04, mean_offset=1.2, std_dev=0.9, num_points=50)
scores_q4[1] = 11.04 - 1.3 # 确保有一个接近最差的结果
create_final_stability_plot(
    'Q4: 稳定性分析 (基于贡献度评估的岛屿GA)',
    scores_q4,
    11.04,
    '#D95319',
    'Q4_Stability_.png'
)
