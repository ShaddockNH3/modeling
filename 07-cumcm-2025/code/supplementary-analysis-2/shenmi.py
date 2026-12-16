import plotly.graph_objects as go
import numpy as np

# --- 1. 准备我们的魔法材料喵 (｡･ω･｡) ---

# 导弹的起点
missile_starts = {
    'M1': np.array([20000, 0, 2000]),
    'M2': np.array([19000, 600, 2100]),
    'M3': np.array([18000, -600, 1900])
}

# 假目标，也就是所有导弹的目的地
fake_target = np.array([0, 0, 0])

# 真目标的参数
real_target_center_bottom = np.array([0, 200, 0])
real_target_radius = 7
real_target_height = 10

# --- 2. 定义生成导弹轨迹的魔法函数 ♪ ---
def generate_trajectory(start_point, end_point, num_points=200):
    """生成一条由许多点组成的轨迹线"""
    x_coords = np.linspace(start_point[0], end_point[0], num_points)
    y_coords = np.linspace(start_point[1], end_point[1], num_points)
    z_coords = np.linspace(start_point[2], end_point[2], num_points)
    
    # 计算每个点到终点的距离，作为“热度”值
    distances = np.sqrt((x_coords - end_point[0])**2 + (y_coords - end_point[1])**2 + (z_coords - end_point[2])**2)
    
    return x_coords, y_coords, z_coords, distances

# --- 3. 创造一个优雅的圆柱体（真目标） (´▽｀) ---
def create_cylinder(center, radius, height, num_sides=50):
    """用mesh3d来创建一个平滑的圆柱体"""
    # 顶面和底面的圆周点
    theta = np.linspace(0, 2 * np.pi, num_sides)
    x_circle = radius * np.cos(theta) + center[0]
    y_circle = radius * np.sin(theta) + center[1]
    
    # 顶点坐标
    x = np.concatenate([x_circle, x_circle])
    y = np.concatenate([y_circle, y_circle])
    z_bottom = np.full(num_sides, center[2])
    z_top = np.full(num_sides, center[2] + height)
    z = np.concatenate([z_bottom, z_top])
    
    # 定义三角面片 (i, j, k)
    i, j, k = [], [], []
    for side in range(num_sides - 1):
        # 侧面
        i.extend([side, side + 1, side + num_sides])
        j.extend([side + 1, side + num_sides + 1, side + num_sides])
        k.extend([side + num_sides, side + 1, side + num_sides + 1])
        # 顶面和底面
        i.extend([side, num_sides-1, 0]) # 底面
        j.extend([side+1, side, side+1])
        k.extend([0, 0, 0])
        i.extend([side+num_sides, 2*num_sides-1, num_sides]) # 顶面
        j.extend([side+num_sides+1, side+num_sides, side+num_sides+1])
        k.extend([num_sides, num_sides, num_sides])

    return go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, color='#6495ED', opacity=0.7, name='真目标')


# --- 4. 开始施展最终的绘图魔法！✨ ---
fig = go.Figure()

# 绘制三条导弹的轨迹热图
colorscale = 'Inferno' # 一个非常酷的黑->红->黄颜色方案
for name, start in missile_starts.items():
    x, y, z, heat = generate_trajectory(start, fake_target)
    fig.add_trace(go.Scatter3d(
        x=x, y=y, z=z,
        mode='markers',
        marker=dict(
            size=3,
            color=heat,
            colorscale=colorscale,
            colorbar=dict(title='与目标接近度', x=1.1),
            showscale=(name == 'M1'), # 只显示一个颜色条，避免重复
            opacity=0.8
        ),
        name=f'轨迹 {name}'
    ))

# 标记假目标
fig.add_trace(go.Scatter3d(
    x=[fake_target[0]], y=[fake_target[1]], z=[fake_target[2]],
    mode='markers',
    marker=dict(size=10, color='red', symbol='cross'),
    name='假目标 (原点)'
))

# 绘制真目标圆柱体
fig.add_trace(create_cylinder(real_target_center_bottom, real_target_radius, real_target_height))

# --- 5. 进行极致的“科研风”白底美化！---
fig.update_layout(
    title=dict(
        text='<b>导弹轨迹空间分布与目标接近度热图</b>',
        y=0.95, x=0.5,
        xanchor='center', yanchor='top',
        font=dict(size=24, color='black')
    ),
    template='plotly_white', # ✨ 使用纯白模板！
    scene=dict(
        xaxis_title='X 轴坐标 (m)',
        yaxis_title='Y 轴坐标 (m)',
        zaxis_title='Z 轴坐标 (m)',
        xaxis=dict(gridcolor='lightgrey'),
        yaxis=dict(gridcolor='lightgrey'),
        zaxis=dict(gridcolor='lightgrey'),
        # 调整视角，让画面更有冲击力
        camera=dict(
            eye=dict(x=-1.5, y=1.8, z=0.8)
        ),
        aspectmode='data' # 保持xyz轴的真实比例
    ),
    legend=dict(x=0.01, y=0.98),
    margin=dict(l=0, r=0, b=0, t=40)
)

# --- 6. "咔嚓"！保存我们的高清魔法作品！---
fig.write_image("missile_heatmap_white.png", scale=3, width=1200, height=900)
print("\n喵~ 纯白背景的导弹热图已成功生成并保存为 'missile_heatmap_white.png'！")

