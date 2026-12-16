import numpy as np
import random

# 假设的城市和山景数据
cities = [
    {"name": "成都", "mountain": "峨眉山", "ticket_price": 160},
    {"name": "张家界", "mountain": "张家界国家森林公园", "ticket_price": 248},
    {"name": "黄山", "mountain": "黄山风景区", "ticket_price": 230},
    {"name": "泰山", "mountain": "泰山", "ticket_price": 115},
    {"name": "华山", "mountain": "华山", "ticket_price": 160},
    {"name": "北京", "mountain": "八达岭长城", "ticket_price": 180},
    {"name": "上海", "mountain": "佘山", "ticket_price": 100},
    {"name": "广州", "mountain": "白云山", "ticket_price": 120},
    {"name": "深圳", "mountain": "梧桐山", "ticket_price": 80},
    {"name": "杭州", "mountain": "西湖群山", "ticket_price": 150},
]

# 虚构的10个城市之间的高铁票价矩阵
train_fares = {
    # 从 "成都" 出发
    ("成都", "张家界"): 500,
    ("成都", "黄山"): 600,
    ("成都", "泰山"): 650,
    ("成都", "华山"): 700,
    ("成都", "北京"): 800,
    ("成都", "上海"): 1000,
    ("成都", "广州"): 900,
    ("成都", "深圳"): 1100,
    ("成都", "杭州"): 1200,

    # 从 "张家界" 出发
    ("张家界", "成都"): 500,
    ("张家界", "黄山"): 450,
    ("张家界", "泰山"): 500,
    ("张家界", "华山"): 550,
    ("张家界", "北京"): 1200,
    ("张家界", "上海"): 1100,
    ("张家界", "广州"): 400,
    ("张家界", "深圳"): 600,
    ("张家界", "杭州"): 800,

    # 从 "黄山" 出发
    ("黄山", "成都"): 600,
    ("黄山", "张家界"): 450,
    ("黄山", "泰山"): 300,
    ("黄山", "华山"): 350,
    ("黄山", "北京"): 1000,
    ("黄山", "上海"): 200,
    ("黄山", "广州"): 800,
    ("黄山", "深圳"): 950,
    ("黄山", "杭州"): 100,

    # 从 "泰山" 出发
    ("泰山", "成都"): 650,
    ("泰山", "张家界"): 500,
    ("泰山", "黄山"): 300,
    ("泰山", "华山"): 400,
    ("泰山", "北京"): 350,
    ("泰山", "上海"): 500,
    ("泰山", "广州"): 1000,
    ("泰山", "深圳"): 1150,
    ("泰山", "杭州"): 600,

    # 从 "华山" 出发
    ("华山", "成都"): 700,
    ("华山", "张家界"): 550,
    ("华山", "黄山"): 350,
    ("华山", "泰山"): 400,
    ("华山", "北京"): 1100,
    ("华山", "上海"): 950,
    ("华山", "广州"): 1200,
    ("华山", "深圳"): 1000,
    ("华山", "杭州"): 800,

    # 从 "北京" 出发
    ("北京", "成都"): 800,
    ("北京", "张家界"): 1200,
    ("北京", "黄山"): 1000,
    ("北京", "泰山"): 350,
    ("北京", "华山"): 1100,
    ("北京", "上海"): 400,
    ("北京", "广州"): 1800,
    ("北京", "深圳"): 2000,
    ("北京", "杭州"): 700,

    # 从 "上海" 出发
    ("上海", "成都"): 1000,
    ("上海", "张家界"): 1100,
    ("上海", "黄山"): 200,
    ("上海", "泰山"): 500,
    ("上海", "华山"): 950,
    ("上海", "北京"): 400,
    ("上海", "广州"): 1500,
    ("上海", "深圳"): 1300,
    ("上海", "杭州"): 100,

    # 从 "广州" 出发
    ("广州", "成都"): 900,
    ("广州", "张家界"): 400,
    ("广州", "黄山"): 800,
    ("广州", "泰山"): 1000,
    ("广州", "华山"): 1200,
    ("广州", "北京"): 1800,
    ("广州", "上海"): 1500,
    ("广州", "深圳"): 150,
    ("广州", "杭州"): 1200,

    # 从 "深圳" 出发
    ("深圳", "成都"): 1100,
    ("深圳", "张家界"): 600,
    ("深圳", "黄山"): 950,
    ("深圳", "泰山"): 1150,
    ("深圳", "华山"): 1000,
    ("深圳", "北京"): 2000,
    ("深圳", "上海"): 1300,
    ("深圳", "广州"): 150,
    ("深圳", "杭州"): 1000,

    # 从 "杭州" 出发
    ("杭州", "成都"): 1200,
    ("杭州", "张家界"): 800,
    ("杭州", "黄山"): 100,
    ("杭州", "泰山"): 600,
    ("杭州", "华山"): 800,
    ("杭州", "北京"): 700,
    ("杭州", "上海"): 100,
    ("杭州", "广州"): 1200,
    ("杭州", "深圳"): 1000,
}

# 注意：实际的高铁票价矩阵应该是对称的，即 A 到 B 的票价等于 B 到 A 的票价。

# 蚁群算法参数
num_ants = 10  # 蚂蚁数量
num_iterations = 100  # 迭代次数
decay = 0.5  # 信息素的衰减率
alpha = 1  # 信息素的重要程度
beta = 1  # 距离的惩罚（这里简化为1，实际可以根据需要调整）

# 初始化信息素矩阵
pheromone_matrix = {(city1, city2): 1.0 for city1 in cities for city2 in cities if city1 != city2}

def choose_next_city(current_city, remaining_cities, pheromone_matrix):
    # 根据信息素和票价选择下一个城市
    probabilities = []
    for city in remaining_cities:
        fare = train_fares.get((current_city['name'], city['name']), 0)
        prob = (pheromone_matrix[(current_city['name'], city['name'])]) ** alpha * ((1 / fare) ** beta)
        probabilities.append((city, prob))
    
    # 根据概率选择城市
    return random.choices([a[0] for a in probabilities], [a[1] for a in probabilities], weights=None)[0]

def calculate_total_cost(path, cities):
    # 计算总花费（这里只考虑门票和高铁票价）
    total_cost = sum([city['ticket_price'] for city in path])
    for i in range(len(path) - 1):
        total_cost += train_fares.get((path[i]['name'], path[i+1]['name']), 0)
    return total_cost

def update_pheromone(pheromone_matrix, best_cost, decay):
    # 更新信息素矩阵
    for city1 in cities:
        for city2 in cities:
            if city1 != city2:
                pheromone_matrix[(city1['name'], city2['name'])] *= decay
                if (city1['name'], city2['name']) in best_path_edges:
                    pheromone_matrix[(city1['name'], city2['name'])] += 1 / best_cost

# 蚁群算法主循环
best_path = None
best_cost = float('inf')
for _ in range(num_iterations):
    paths = []
    costs = []
    
    for _ in range(num_ants):
        path = [random.choice(cities)]
        remaining_cities = [city for city in cities if city not in path]
        while remaining_cities:
            next_city = choose_next_city(path[-1], remaining_cities, pheromone_matrix)
            path.append(next_city)
            remaining_cities.remove(next_city)
        
        cost = calculate_total_cost(path, cities)
        paths.append(path)
        costs.append(cost)
    
    # 检查是否有更好的路径
    if min(costs) < best_cost:
        best_cost = min(costs)
        best_path = paths[costs.index(best_cost)]
        best_path_edges = {(path[i]['name'], path[i+1]['name']) for i in range(len(path) - 1)}

    # 更新信息素
    update_pheromone(pheromone_matrix, best_cost, decay)

# 输出结果
print("最佳路径:", [city['name'] for city in best_path])
print("总花费:", best_cost)
print("游览的山景数量:", len(best_path))
