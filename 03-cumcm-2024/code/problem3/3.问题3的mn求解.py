import random
import numpy as np

# 定义零配件、中间成品和成品的类
class Part:
    def __init__(self, defect_rate, purchase_price, detection_cost):
        self.defect_rate = defect_rate
        self.purchase_price = purchase_price
        self.detection_cost = detection_cost

class SemiProduct:
    def __init__(self, defect_rate, assemble_cost, detection_cost, disassemble_cost):
        self.defect_rate = defect_rate
        self.assemble_cost = assemble_cost
        self.detection_cost = detection_cost
        self.disassemble_cost = disassemble_cost

class FinalProduct:
    def __init__(self, defect_rate, assemble_cost, detection_cost, disassemble_cost, market_price, exchange_loss):
        self.defect_rate = defect_rate
        self.assemble_cost = assemble_cost
        self.detection_cost = detection_cost
        self.disassemble_cost = disassemble_cost
        self.market_price = market_price
        self.exchange_loss = exchange_loss

# 计算总成本函数
def calculate_total_cost(parts, semi_products, final_product, detect_flags):

    # 计算零配件的检测通过率
    part_passes = [random.random() > part.defect_rate for part in parts]

    # 根据零配件检测通过率计算中间成品的通过率
    semi_passes = []
    parts_per_semi = len(parts) // len(semi_products)
    for i, semi in enumerate(semi_products):
        start = i * parts_per_semi
        end = start + parts_per_semi
        semi_passes.append(all(part_passes[start:end]) and (random.random() > semi.defect_rate))

    # 计算成品的通过率
    final_pass = all(semi_passes) and (random.random() > final_product.defect_rate)

    # 计算检测成本
    detection_cost = sum(part.detection_cost for part, flag in zip(parts, detect_flags[:len(parts)]) if flag)
    detection_cost += sum(semi.detection_cost for semi, flag in zip(semi_products, detect_flags[len(parts):len(parts)+len(semi_products)]) if flag)
    if detect_flags[-2]:
        detection_cost += final_product.detection_cost

    # 计算装配成本
    assemble_cost = sum(semi.assemble_cost for semi in semi_products) + final_product.assemble_cost

    # 计算市场调换损失
    market_loss = 0
    if not final_pass and not detect_flags[-2]:
        market_loss = final_product.exchange_loss

    # 计算拆解费用或报废损失
    disassemble_cost = 0
    if not final_pass:
        if detect_flags[-1]:
            disassemble_cost = final_product.disassemble_cost
        else:
            scrap_cost = final_product.assemble_cost
            disassemble_cost = scrap_cost

    total_cost = detection_cost + assemble_cost + market_loss + disassemble_cost
    return total_cost

# 生成零配件、中间成品和成品的实例
def generate_case(m, n):
    parts = [Part(0.10, 8, 1.375) for _ in range(n)]
    semi_products = [SemiProduct(0.10, 8, 4, 6) for _ in range(m)]
    final_product = FinalProduct(0.10, 8, 4, 6, 25 * n, 5 * n)
    return parts, semi_products, final_product

# 模拟生产过程
def simulate_production(m, n, simulations=1000):
    parts, semi_products, final_product = generate_case(m, n)
    detect_flags = [True] * (n + m + 2)  # 所有的检测和拆解标志都设置为True

    total_costs = []
    for _ in range(simulations):
        total_cost = calculate_total_cost(parts, semi_products, final_product, detect_flags)
        total_costs.append(total_cost)

    average_cost = np.mean(total_costs)
    return average_cost

# 输入m和n
m = int(input("请输入中间成品的数量（m）："))
n = int(input("请输入零配件的数量（n）："))

# 运行模拟
average_cost = simulate_production(m, n)
print(f"对于{m}道工序、{n}个零配件的平均总成本为：{average_cost:.2f}")
