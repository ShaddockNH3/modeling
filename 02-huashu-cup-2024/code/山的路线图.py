import matplotlib.pyplot as plt
import networkx as nx

# 定义山及其地理位置（简化）
mountains = {
    "华山": (108.9398, 34.3416),
    "嵩山": (112.4540, 34.6180),
    "天门山": (110.4847, 29.1228),
    "岳麓山": (112.9388, 28.2282),
    "黄山": (118.2936, 29.7147),
    "庐山": (116.0019, 29.5563),
    "武夷山": (118.0328, 27.7615)
}

# 创建图
G = nx.Graph()

# 添加节点
for mountain, pos in mountains.items():
    G.add_node(mountain, pos=pos)

# 添加边
edges = [
    ("华山", "嵩山"),
    ("嵩山", "天门山"),
    ("天门山", "岳麓山"),
    ("岳麓山", "庐山"),
    ("庐山","黄山" ),
    ("黄山", "武夷山")
]
G.add_edges_from(edges)

# 获取节点位置
pos = nx.get_node_attributes(G, 'pos')

# 解决乱码问题
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置默认字体为 SimHei
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 绘制图
plt.figure(figsize=(12, 8))
nx.draw(G, pos, with_labels=True, node_size=3000, node_color="skyblue", font_size=10, font_weight="bold", edge_color="gray", width=2)

# 标题
plt.title("144小时山景游览路线图")
plt.show()
