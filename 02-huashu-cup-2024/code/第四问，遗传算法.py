import heapq
import numpy as np
import random

# 定义城市和高铁旅行时间（小时）
cities = ["广州",
    "佛山",
    "深圳",
    "珠海",
    "福州",
    "南昌",
    "厦门",
    "桂林",
    "杭州",
    "南京",
    "宁波",
    "上海",
    "苏州",
    "长沙",
    "无锡",
    "武汉",
    "郑州",
    "合肥",
    "徐州",
    "烟台",
    "张家界",
    "济南",
    "青岛",
    "洛阳",
    "重庆",
    "北京",
    "成都",
    "天津",
    "西安"]

# 提供的原始数据
raw_travel_time = [
    [0,1,1,2,9,7,7,4,11,15,1,14,14,4,15,7,1,12,16,13,11,14,18,12,12,15,13,15,14],
    [1,0,2,3,6,3,6,5,12,16,11,14,15,5,16,8,11,13,17,14,12,15,19,13,13,16,14,16,15],
    [1,2,0,4,8,7,5,5,15,15,1,14,14,4,15,7,1,12,16,13,11,14,18,12,12,15,13,15,14],
    [2,3,4,0,7,7,6,7,17,16,11,15,16,6,17,9,12,14,18,15,13,15,19,13,13,16,14,16,15],
    [9,6,8,7,0,5,2,16,6,11,7,9,13,9,14,1,14,7,1,14,13,17,2,12,21,15,24,14,19],
    [7,3,7,7,5,0,9,14,5,7,7,6,7,4,7,4,7,5,7,11,11,17,19,1,17,12,18,11,14],
    [7,6,5,6,2,9,0,12,1,13,8,11,14,1,15,11,15,8,11,15,13,17,21,15,22,21,23,2,27],
    [4,5,5,7,16,14,12,0,13,16,22,19,11,13,14,17,18,16,18,2,1,23,25,26,14,2,15,2,23],
    [11,12,15,17,6,5,1,13,0,2,1,2,19,11,4,6,9,4,9,9,19,7,8,12,21,1,23,9,15],
    [15,16,15,16,11,7,13,16,2,0,4,2,2,19,11,5,8,3,5,8,18,5,6,1,19,8,22,7,15],
    [1,11,1,11,7,7,8,22,1,4,0,3,5,12,5,7,1,4,7,9,19,7,8,12,21,1,23,9,15],
    [14,14,14,15,9,6,11,19,2,2,3,0,1,9,2,6,8,4,7,9,18,6,7,11,2,9,23,8,14],
    [14,15,14,16,13,7,14,11,19,2,5,1,0,11,1,7,8,3,6,9,19,6,7,7,19,9,9,8,15],
    [4,5,4,6,9,4,1,13,11,19,12,9,11,0,12,3,5,3,8,7,4,1,11,7,11,11,14,1,1],
    [15,16,15,17,14,7,15,14,4,11,5,2,1,12,0,7,8,3,8,9,19,4,5,11,19,9,9,8,15],
    [7,8,7,9,1,4,11,17,6,5,7,6,7,3,7,0,7,5,9,8,7,6,7,5,9,8,1,1,14],
    [1,11,1,12,14,7,15,18,9,8,1,8,8,5,8,7,0,5,6,5,9,4,5,7,9,5,1,7,4],
    [12,13,12,14,7,5,8,16,4,3,4,4,3,3,3,5,5,0,4,6,7,4,5,5,8,7,19,9,1],
    [16,17,16,18,1,7,11,18,9,5,7,7,6,8,8,9,6,4,0,7,2,4,5,5,14,5,23,5,7],
    [13,14,13,15,14,11,15,2,9,8,9,9,9,7,9,8,5,6,7,0,23,2,3,5,21,8,24,6,15],
    [11,12,11,13,13,11,13,1,19,18,19,18,19,4,19,7,9,7,2,23,0,22,23,24,12,22,17,18,23],
    [14,15,14,15,17,17,17,23,7,5,7,6,6,1,4,6,4,4,4,2,22,0,2,23,18,3,22,2,8],
    [18,19,18,19,2,19,21,25,8,6,8,7,7,11,5,7,5,5,5,3,23,2,0,1,2,6,25,5,12],
    [12,13,12,13,12,1,15,26,12,1,12,11,7,7,11,5,7,5,5,5,24,23,1,0,14,6,19,8,8],
    [12,13,12,13,21,17,22,14,21,19,21,2,19,11,19,9,9,8,14,21,12,18,2,14,0,14,2,15,1],
    [15,16,15,16,15,12,21,2,1,8,1,9,9,11,9,8,5,7,5,8,22,3,6,6,14,0,15,1,9],
    [13,14,13,14,24,18,23,15,23,22,23,23,9,14,9,1,1,19,23,24,17,22,25,19,2,15,0,2,7],
    [15,16,15,16,14,11,2,2,9,7,9,8,8,1,8,1,7,9,5,6,18,2,5,8,15,1,2,0,12],
    [14,15,14,15,19,14,27,23,15,15,15,14,15,1,15,14,4,1,7,15,23,8,12,8,1,9,7,12,0],
]


travel_time = np.array(raw_travel_time) / 2

# 定义每个城市的游玩时间（小时）
play_time = {
    "广州": 2.5,
    "佛山": 48,
    "深圳": 2.5,
    "珠海": 2.5,
    "福州": 4,
    "南昌": 4,
    "厦门": 2.5,
    "桂林": 1.5,
    "杭州": 2,
    "南京": 4,
    "宁波": 1.5,
    "上海": 4,
    "苏州": 4,
    "长沙": 4,
    "无锡": 4,
    "武汉": 2.5,
    "郑州": 72,
    "合肥": 2,
    "徐州": 2.5,
    "烟台": 1,
    "张家界": 4,
    "济南": 4,
    "青岛": 1.5,
    "洛阳": 1.5,
    "重庆": 48,
    "北京": 1.5,
    "成都": 4,
    "天津": 4,
    "西安": 1
}

# 定义每个城市的游览费用（元）
ticket_price = {
    "广州": 100,
    "佛山": 80,
    "深圳": 120,
    "珠海": 90,
    "福州": 110,
    "南昌": 70,
    "厦门": 100,
    "桂林": 60,
    "杭州": 150,
    "南京": 130,
    "宁波": 80,
    "上海": 200,
    "苏州": 140,
    "长沙": 110,
    "无锡": 90,
    "武汉": 100,
    "郑州": 70,
    "合肥": 80,
    "徐州": 70,
    "烟台": 60,
    "张家界": 150,
    "济南": 100,
    "青岛": 80,
    "洛阳": 70,
    "重庆": 90,
    "北京": 200,
    "成都": 130,
    "天津": 100,
    "西安": 120
}

# 每1/280小时的高铁费用是414/900元，换算到每小时的高铁费用
high_speed_rail_cost_per_hour = (414 / 900) * 280

# 计算每个城市之间的高铁费用
travel_cost = travel_time * high_speed_rail_cost_per_hour

# 早上6点到晚上12点的有效游玩时间（80小时）
available_time = 80
# 设置预算上限（例如1000元）
budget_limit = 10000

# 遗传算法参数
population_size = 100
generations = 500
mutation_rate = 0.01
tournament_size = 5

# 初始种群生成，确保从广州开始
def generate_initial_population(size):
    population = []
    for _ in range(size):
        individual = list(range(1, len(cities)))  # 从1开始，避免广州（0）
        random.shuffle(individual)
        individual = [0] + individual  # 将广州（0）放在最前面
        population.append(individual)
    return population

# 适应度函数计算，考虑时间和费用
def fitness(individual):
    """评价值 = 时间/预算约束内可访问的城市数 - 费用与耗时归一化项。"""
    total_time = play_time[cities[individual[0]]]
    total_cost = ticket_price[cities[individual[0]]]
    count = 1
    for i in range(1, len(individual)):
        next_time = total_time + travel_time[individual[i-1]][individual[i]] + play_time[cities[individual[i]]]
        next_cost = total_cost + travel_cost[individual[i-1]][individual[i]] + ticket_price[cities[individual[i]]]
        if next_time > available_time or next_cost > budget_limit:
            break
        total_time, total_cost = next_time, next_cost
        count += 1
    return count - total_time / (available_time * 100) - total_cost / (budget_limit * 100)

# 选择
def tournament_selection(population, scores, k=tournament_size):
    selected = random.sample(list(zip(population, scores)), k)
    selected.sort(key=lambda x: x[1], reverse=True)
    return selected[0][0]

# 交叉，确保从广州开始
def crossover(parent1, parent2):
    size = len(parent1)
    start, end = sorted(random.sample(range(1, size), 2))  # 从1开始，避免广州
    child = [None]*size
    child[0] = 0  # 确保广州在最前面
    child[start:end] = parent1[start:end]
    pointer = 1
    for gene in parent2:
        if gene not in child:
            while child[pointer] is not None:
                pointer += 1
            child[pointer] = gene
    return child

# 变异，确保从广州开始
def mutate(individual, rate=mutation_rate):
    if random.random() < rate:
        i, j = random.sample(range(1, len(individual)), 2)  # 从1开始，避免广州
        individual[i], individual[j] = individual[j], individual[i]

# 遗传算法主循环
def genetic_algorithm():
    population = generate_initial_population(population_size)
    for generation in range(generations):
        scores = [fitness(ind) for ind in population]
        new_population = []
        for _ in range(population_size):
            parent1 = tournament_selection(population, scores)
            parent2 = tournament_selection(population, scores)
            child = crossover(parent1, parent2)
            mutate(child)
            new_population.append(child)
        population = new_population
        if generation % 50 == 0:
            print(f"Generation {generation}: Best fitness = {max(scores)}")
    
    best_individual = max(population, key=fitness)
    return best_individual

# 计算最佳路线
best_route_indices = genetic_algorithm()
def feasible_prefix(individual):
    total_time = play_time[cities[individual[0]]]
    total_cost = ticket_price[cities[individual[0]]] if 'ticket_price' in globals() else 0
    route = [individual[0]]
    for i in range(1, len(individual)):
        nt = total_time + travel_time[individual[i-1]][individual[i]] + play_time[cities[individual[i]]]
        nc = total_cost + (travel_cost[individual[i-1]][individual[i]] + ticket_price[cities[individual[i]]] if 'ticket_price' in globals() else 0)
        if nt > available_time or nc > budget_limit:
            break
        total_time, total_cost = nt, nc
        route.append(individual[i])
    return route
best_route_indices = feasible_prefix(best_route_indices)
best_route_cities = [cities[i] for i in best_route_indices]
print("最佳游玩路线: ", best_route_cities)
