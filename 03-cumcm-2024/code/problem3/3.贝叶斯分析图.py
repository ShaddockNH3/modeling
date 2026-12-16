import random
import numpy as np
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

# 定义零配件和成品的类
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
    def __init__(self, defect_rate, assemble_cost, detection_cost, market_price, exchange_loss, disassemble_cost):
        self.defect_rate = defect_rate
        self.assemble_cost = assemble_cost
        self.detection_cost = detection_cost
        self.market_price = market_price
        self.exchange_loss = exchange_loss
        self.disassemble_cost = disassemble_cost

# 引入误差的次品率
def apply_defect_rate_with_error(defect_rate, error_range=0.02):
    return defect_rate + random.uniform(-error_range, error_range)

# 计算总成本函数，加入误差
def calculate_total_cost(case, detect_flags, error_range=0.02):

    # 获取各部件和产品
    part1 = case["零配件1"]
    part2 = case["零配件2"]
    part3 = case["零配件3"]
    part4 = case["零配件4"]
    part5 = case["零配件5"]
    part6 = case["零配件6"]
    part7 = case["零配件7"]
    part8 = case["零配件8"]
    semi1 = case["半成品1"]
    semi2 = case["半成品2"]
    semi3 = case["半成品3"]
    final_product = case["成品"]

    # 应用误差后的次品率
    defect_rates = [apply_defect_rate_with_error(part.defect_rate, error_range) for part in [part1, part2, part3, part4, part5, part6, part7, part8]]

    # 计算零配件的检测通过率
    part_passes = [random.random() > defect_rate for defect_rate in defect_rates]

    # 根据零配件检测通过率计算半成品的通过率
    semi1_pass = part_passes[0] and part_passes[1] and part_passes[2] and (random.random() > semi1.defect_rate)
    semi2_pass = part_passes[3] and part_passes[4] and part_passes[5] and (random.random() > semi2.defect_rate)
    semi3_pass = part_passes[6] and part_passes[7] and (random.random() > semi3.defect_rate)

    # 计算成品的通过率
    final_pass = semi1_pass and semi2_pass and semi3_pass and (random.random() > final_product.defect_rate)

    # 计算检测成本
    detection_cost = sum(part.detection_cost for part, flag in zip([part1, part2, part3, part4, part5, part6, part7, part8], detect_flags[:8]) if flag)
    detection_cost += sum(semi.detection_cost for semi, flag in zip([semi1, semi2, semi3], detect_flags[8:11]) if flag)
    if detect_flags[11]:
        detection_cost += final_product.detection_cost

    # 计算装配成本
    assemble_cost = semi1.assemble_cost + semi2.assemble_cost + semi3.assemble_cost + final_product.assemble_cost

    # 计算市场调换损失
    market_loss = 0
    if not final_pass and not detect_flags[11]:
        market_loss = final_product.exchange_loss * (1 - final_pass)

    # 计算拆解费用或报废损失
    disassemble_cost = 0
    if not final_pass:
        if detect_flags[12]:
            disassemble_cost = final_product.disassemble_cost
        else:
            scrap_cost = final_product.assemble_cost * (1 - final_pass)
            disassemble_cost = scrap_cost

    total_cost = detection_cost + assemble_cost + market_loss + disassemble_cost
    return total_cost, final_pass

# 并行生成数据集，用于训练决策模型
def generate_simulation_data(case, num_samples=1000000, simulations_per_config=1000, error_range=0.02):
    X = []  # 特征集合
    y = []  # 成本集合
    pass_probabilities = []  # 成品通过率的期望值集合

    def simulate_single_config(detect_flags):
        total_costs = []
        pass_count = 0

        # 对每个决策方案进行多次模拟
        for _ in range(simulations_per_config):
            total_cost, final_pass = calculate_total_cost(case, detect_flags, error_range)
            total_costs.append(total_cost)
            if final_pass:
                pass_count += 1

        # 计算平均成本和通过率的期望值
        average_cost = np.mean(total_costs)
        pass_probability = pass_count / simulations_per_config

        return detect_flags, average_cost, pass_probability

    detect_combinations = [(detect_part1, detect_part2, detect_part3, detect_part4, detect_part5, detect_part6,
                            detect_part7, detect_part8, detect_semi1, detect_semi2, detect_semi3, detect_final, disassemble)
                           for detect_part1 in [True, False]
                           for detect_part2 in [True, False]
                           for detect_part3 in [True, False]
                           for detect_part4 in [True, False]
                           for detect_part5 in [True, False]
                           for detect_part6 in [True, False]
                           for detect_part7 in [True, False]
                           for detect_part8 in [True, False]
                           for detect_semi1 in [True, False]
                           for detect_semi2 in [True, False]
                           for detect_semi3 in [True, False]
                           for detect_final in [True, False]
                           for disassemble in [True, False]]

    results = Parallel(n_jobs=-1)(delayed(simulate_single_config)(detect_flags) for detect_flags in detect_combinations[:num_samples])

    for detect_flags, average_cost, pass_probability in results:
        X.append(detect_flags)
        y.append(average_cost)
        pass_probabilities.append(pass_probability)

    return np.array(X), np.array(y), np.array(pass_probabilities)

# 贝叶斯过程可视化
def visualize_bayesian_process(costs, pass_probabilities):
    plt.figure(figsize=(10, 6))
    plt.scatter(costs, pass_probabilities, c=pass_probabilities, cmap='RdYlBu', edgecolor='k')
    plt.title('Bayesian Process: Cost vs. Pass Probability')
    plt.xlabel('Total Cost')
    plt.ylabel('Pass Probability')
    plt.colorbar(label='Pass Probability')
    plt.show()

# 输入数据
case3 = {
    "零配件1": Part(0.10, 2, 1),
    "零配件2": Part(0.10, 8, 1),
    "零配件3": Part(0.10, 12, 2),
    "零配件4": Part(0.10, 2, 1),
    "零配件5": Part(0.10, 8, 1),
    "零配件6": Part(0.10, 12, 2),
    "零配件7": Part(0.10, 8, 1),
    "零配件8": Part(0.10, 12, 2),
    "半成品1": SemiProduct(0.10, 8, 4, 6),
    "半成品2": SemiProduct(0.10, 8, 4, 6),
    "半成品3": SemiProduct(0.10, 8, 4, 6),
    "成品": FinalProduct(0.10, 8, 6, 200, 40, 10)
}

# 生成数据
X, y, pass_probabilities = generate_simulation_data(case3, num_samples=100, simulations_per_config=50)

# 贝叶斯过程的可视化（可视化总成本与通过率的关系）
visualize_bayesian_process(y, pass_probabilities)
