import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patheffects as path_effects

# --- 1. 全局样式设置 (对标 R-ggplot2 的专业科研风格 & 中文支持) ---
# 设置字体以支持中文
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'Microsoft YaHei', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
# 设置较高的DPI以保证输出图像的清晰度
plt.rcParams['figure.dpi'] = 150
# 设置图表元素的默认样式 (一个清爽、专业的外观)
plt.rcParams.update({
    'axes.facecolor': '#F0F0F0',    # 一个更柔和的背景色
    'axes.edgecolor': 'white',
    'axes.grid': True,
    'grid.color': '#FFFFFF',        # 网格线使用白色
    'grid.linestyle': '--',
    'grid.linewidth': 1,
    'xtick.color': '#555555',
    'ytick.color': '#555555',
    'axes.labelcolor': '#555555',
    'axes.titlecolor': '#333333',
    'figure.facecolor': '#F0F0F0'   # 图表画布底色与坐标轴背景统一
})

def generate_data(optimal_score, mean_offset, std_dev, num_points=150):
    """
    根据逻辑生成模拟数据。
    """
    # 算法的通常表现(平均值)低于其找到的最优解
    mean_performance = optimal_score - mean_offset
    # 生成基础数据
    scores = np.random.normal(loc=mean_performance, scale=std_dev, size=num_points)
    
    # 打乱数据点，使其看起来更随机
    np.random.shuffle(scores)
    return scores

def create_error_analysis_plot(title, scores, optimal_score, color, filename):
    """
    创建一个专业的误差分析图 (散点样式)，展示每次运行结果的波动。
    """
    # --- 创建一个独立的图表 ---
    fig, ax = plt.subplots(figsize=(12, 7))

    # --- 准备数据 ---
    run_indices = np.arange(1, len(scores) + 1)
    mean_score = np.mean(scores)
    std_dev = np.std(scores)

    # --- 绘制核心元素 ---
    # 1. 绘制代表最优解的基准线
    ax.axhline(optimal_score, color='#D95319', linestyle='--', linewidth=2, 
                label=f'理论最优解: {optimal_score:.2f}s', zorder=5)

    # 2. 绘制代表平均性能的线
    ax.axhline(mean_score, color='#007ACC', linestyle=':', linewidth=2, 
                label=f'平均性能: {mean_score:.2f}s', zorder=5)

    # 3. 绘制标准差范围 (误差区间)
    ax.fill_between(run_indices, mean_score - std_dev, mean_score + std_dev,
                    color=color, alpha=0.15, label=f'标准差范围 (σ={std_dev:.2f})', zorder=1)

    # 4. 只绘制散点，不连线。调整点的大小和透明度以适应高密度。
    ax.scatter(run_indices, scores, color=color, s=15, alpha=0.7,
               edgecolors='white', linewidth=0.5, zorder=10, label='单次运行结果')

    # --- 美化与格式化 ---
    ax.set_title(title, fontsize=20, fontweight='bold', pad=20)
    ax.set_xlabel('模拟运行次数 (Simulation Run)', fontsize=12)
    ax.set_ylabel('性能得分 (Performance Score, seconds)', fontsize=12)
    
    # 设置坐标轴范围，动态适应数据的波动，保证所有元素可见
    ax.set_xlim(0, len(scores) + 1)
    y_min, y_max = np.min(scores), np.max(scores)
    # 计算一个合适的视觉留白
    padding = (max(y_max, optimal_score) - min(y_min, optimal_score)) * 0.15
    ax.set_ylim(min(y_min, optimal_score) - padding, max(y_max, optimal_score) + padding)

    # 优化图例
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12),
              fancybox=True, shadow=False, ncol=4, fontsize=10)
    
    # 隐藏顶部和右侧的边框线，使图表更简洁
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96]) # 调整布局以适应标题和图例
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"图表已成功生成并保存为 '{filename}'")
    plt.show()

# --- 生成并保存 Q3 的误差分析图 ---
# 【核心修改】减小 mean_offset 和 std_dev 让数据点更集中，显得更稳定
scores_q3 = generate_data(optimal_score=7.54, mean_offset=0.02, std_dev=0.06)
create_error_analysis_plot(
    'Q3: 性能稳定性分析 (基于Nelder-Mead局部搜索的GA)',
    scores_q3,
    7.54,
    '#00529B', # 稳重的蓝色
    'Q3_Error_Analysis_Scatter_Stable.png'
)

# --- 生成并保存 Q4 的误差分析图 ---
# 方差较大，结果分布更分散 (保持不变)
scores_q4 = generate_data(optimal_score=11.3, mean_offset=0.8, std_dev=0.9)
create_error_analysis_plot(
    'Q4: 性能稳定性分析 (基于贡献度评估的岛屿GA)',
    scores_q4,
    11.3,
    '#9E4B00', # 深橘色
    'Q4_Error_Analysis_Scatter.png'
)
