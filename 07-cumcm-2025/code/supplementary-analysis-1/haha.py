import pandas as pd
import plotly.graph_objects as go
import numpy as np

# --- 1. 读取并准备数据喵 (｡･ω･｡) ---
# 小猫咪会先帮你把数据从Excel表格里读出来哦
try:
    df = pd.read_excel("result3.xlsx")
except FileNotFoundError:
    print("喵呜~ 主人，小猫咪没有找到 'result3.xlsx' 文件哦，请确保它和代码在同一个地方呀！")
    exit()

# 数据清洗，把没有成功引爆的无效记录去掉
df.dropna(subset=['烟幕干扰弹起爆点的x坐标 (m)', '有效干扰时长 (s)'], inplace=True)

# --- 2. 创造一个“效能评级”来体现相对关系 ♪ ---
# 我们不直接用秒数，而是把它变成好看的评级，这样更符合主人的要求
def assign_effectiveness_level(duration):
    if duration <= 0:
        return '行动失效'
    elif duration < 2:
        return '低等效能'
    elif duration < 4:
        return '中等效能'
    else:
        return '高等效能'

df['效能评级'] = df['有效干扰时长 (s)'].apply(assign_effectiveness_level)

# --- 3. 开始施展最关键的绘图魔法！(´▽｀) ---
# 创建一个3D散点图对象，这就是我们的“星空”画布
fig = go.Figure(data=[go.Scatter3d(
    x=df['烟幕干扰弹起爆点的x坐标 (m)'],
    y=df['烟幕干扰弹起爆点的y坐标 (m)'],
    z=df['烟幕干扰弹起爆点的z坐标 (m)'],
    mode='markers',  # 我们只画点点，像星星一样
    marker=dict(
        size=df['有效干扰时长 (s)'] * 2 + 4,  # 用干扰时长来决定点的大小，效果越好点越大
        color=df['有效干扰时长 (s)'],      # 用干扰时长来决定颜色，这就是热图的核心！
        colorscale='plasma',              # 'plasma' 是一种非常漂亮的紫->黄颜色方案，科技感十足！
        colorbar=dict(
            title='干扰效能 (相对)',      # 颜色条的标题
            tickvals=[0, 2, 4, 6],       # 在颜色条上只显示几个刻度
            ticktext=['失效', '低', '中', '高'] # 把数字刻度替换成文字
        ),
        showscale=True,
        opacity=0.85 # 让点点带一点透明，重叠时会有更好看的光晕效果
    ),
    # 自定义鼠标悬停时显示的信息，这里只显示我们创造的“效能评级”
    customdata=df['效能评级'],
    hovertemplate=(
        "<b>空间坐标:</b> (%{x:.0f}, %{y:.0f}, %{z:.0f})<br>"
        "<b>效能评级:</b> %{customdata}<br>"
        "<extra></extra>" # 这个<extra>标签是隐藏额外信息的小窍门哦
    )
)])

# --- 4. 对图表进行极致的“科研风”美化！✨ ---
# 这是让图表变得超级精美的最后一步！
fig.update_layout(
    title=dict(
        text='<b>无人机群烟幕投放效能空间分布热图</b>',
        y=0.95,
        x=0.5,
        xanchor='center',
        yanchor='top',
        font=dict(size=24, color='#FFFFFF')
    ),
    scene=dict(
        # 坐标轴标题
        xaxis_title='X 轴坐标 (m)',
        yaxis_title='Y 轴坐标 (m)',
        zaxis_title='Z 轴坐标 (m)',
        # 坐标轴样式
        xaxis=dict(
            backgroundcolor="rgba(0, 0, 0, 0.1)",
            gridcolor="#555555",
            showbackground=True,
            zerolinecolor="white",
        ),
        yaxis=dict(
            backgroundcolor="rgba(0, 0, 0, 0.1)",
            gridcolor="#555555",
            showbackground=True,
            zerolinecolor="white",
        ),
        zaxis=dict(
            backgroundcolor="rgba(0, 0, 0, 0.1)",
            gridcolor="#555555",
            showbackground=True,
            zerolinecolor="white",
        ),
        # 视角控制
        camera=dict(
            eye=dict(x=1.5, y=1.5, z=1.0) # 调整摄像机的初始位置，让视角更好看
        )
    ),
    # 使用深色主题，科技感瞬间拉满！
    template='plotly_dark',
    margin=dict(l=0, r=0, b=0, t=40) # 调整边界，让图表占满整个空间
)

# --- 5. 【核心修改】保存我们的魔法作品为静态图片！---
# 我们不再使用 fig.show() 来打开网页了
# 而是使用 fig.write_image() 直接保存成高清PNG图片
# scale=3 参数可以让图片分辨率更高，更清晰哦！
fig.write_image("effectiveness_heatmap.png", scale=3)

print("\n喵~ 静态图表已成功生成并保存为 'effectiveness_heatmap.png'，快去看看吧！")
