import random
import numpy as np
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt
from sklearn import tree

# 定义零配件和成品的类
class Part:
    def __init__(self, defect_rate, purchase_price, detection_cost):
        self.defect_rate = defect_rate
        self.purchase_price = purchase_price
        self.detection_cost = detection_cost


class FinalProduct:
    def __init__(self, defect_rate, assemble_cost, detection_cost, market_price, exchange_loss, disassemble_cost):
        self.defect_rate = defect_rate
        self.assemble_cost = assemble_cost
        self.detection_cost = detection_cost
        self.market_price = market_price
        self.exchange_loss = exchange_loss
        self.disassemble_cost = disassemble_cost


# 引入误差的次品率，通过正态分布模拟
def apply_defect_rate_with_error(defect_rate, error_range=0.06269088936839551):
    # 使用正态分布进行浮动模拟
    return np.random.normal(defect_rate, error_range / 2)



# 计算总成本函数，加入误差
def calculate_total_cost(case, detect_part1=True, detect_part2=True, detect_final=True, disassemble=True, error_range=0.02):
    part1 = case["零配件1"]
    part2 = case["零配件2"]
    final_product = case["成品"]

    # 应用误差后的次品率
    part1_defect = apply_defect_rate_with_error(part1.defect_rate, error_range)
    part2_defect = apply_defect_rate_with_error(part2.defect_rate, error_range)
    final_defect = apply_defect_rate_with_error(final_product.defect_rate, error_range)

    # 判断零配件是否合格
    part1_pass = random.random() > part1_defect
    part2_pass = random.random() > part2_defect

    # 如果有任何一个零配件不合格，成品必定不合格
    if not part1_pass or not part2_pass:
        final_pass = False
    else:
        # 如果两个零配件都合格，成品根据其次品率决定是否合格
        final_pass = random.random() > final_defect

    # 计算检测成本
    detection_cost = 0
    if detect_part1:
        detection_cost += part1.detection_cost
    if detect_part2:
        detection_cost += part2.detection_cost
    if detect_final:
        detection_cost += final_product.detection_cost

    # 计算装配成本
    assemble_cost = final_product.assemble_cost

    # 计算市场调换损失
    market_loss = 0
    if not final_pass and not detect_final:
        market_loss = final_product.exchange_loss * (1 - final_pass)

    # 计算拆解费用或报废损失
    disassemble_cost = 0
    if not final_pass:
        if disassemble:
            disassemble_cost = final_product.disassemble_cost
        else:
            scrap_cost = final_product.assemble_cost * (1 - final_pass)
            disassemble_cost = scrap_cost

    total_cost = detection_cost + assemble_cost + market_loss + disassemble_cost
    return total_cost


# 生成数据集，用于训练决策树模型
def generate_simulation_data(case, num_samples=1000, error_range=0.02):
    X = []  # 特征集合
    y = []  # 成本集合

    for _ in range(num_samples):
        for detect_part1 in [True, False]:
            for detect_part2 in [True, False]:
                for detect_final in [True, False]:
                    for disassemble in [True, False]:
                        # 生成数据集的特征和标签
                        total_cost = calculate_total_cost(case, detect_part1, detect_part2, detect_final, disassemble, error_range)
                        X.append([detect_part1, detect_part2, detect_final, disassemble])
                        y.append(total_cost)

    return np.array(X), np.array(y)


# 表1的六种情况
cases = [
    {
        "零配件1": Part(0.10, 4, 2),
        "零配件2": Part(0.10, 18, 3),
        "成品": FinalProduct(0.10, 6, 3, 56, 6, 5)
    },
    {
        "零配件1": Part(0.20, 4, 2),
        "零配件2": Part(0.20, 18, 3),
        "成品": FinalProduct(0.20, 6, 3, 56, 6, 5)
    },
    {
        "零配件1": Part(0.10, 4, 2),
        "零配件2": Part(0.10, 18, 3),
        "成品": FinalProduct(0.10, 6, 3, 56, 30, 5)
    },
    {
        "零配件1": Part(0.20, 4, 1),
        "零配件2": Part(0.20, 18, 1),
        "成品": FinalProduct(0.20, 6, 2, 56, 30, 5)
    },
    {
        "零配件1": Part(0.10, 4, 8),
        "零配件2": Part(0.20, 18, 1),
        "成品": FinalProduct(0.10, 6, 2, 56, 10, 5)
    },
    {
        "零配件1": Part(0.05, 4, 2),
        "零配件2": Part(0.05, 18, 3),
        "成品": FinalProduct(0.05, 6, 3, 56, 10, 40)
    }
]

# 使用决策树寻找每个case的最优解
def optimize_case(case, case_index):
    # 生成模拟数据
    X, y = generate_simulation_data(case, num_samples=1000)

    # 使用决策树回归模型
    tree_reg = DecisionTreeRegressor(max_depth=5)
    tree_reg.fit(X, y)

    # 可视化决策树
    feature_names = ['Detect Part1', 'Detect Part2', 'Detect Final', 'Disassemble']
    visualize_decision_tree(tree_reg, feature_names, case_index)

    # 模型预测：根据最小成本的组合预测决策
    predicted_costs = tree_reg.predict(X)

    # 找出最优决策
    min_cost_index = np.argmin(predicted_costs)
    optimal_decision = X[min_cost_index]

    return optimal_decision, predicted_costs[min_cost_index]

# 可视化决策树使用 matplotlib
def visualize_decision_tree(tree_reg, feature_names, case_index):
    plt.figure(figsize=(20,10))
    tree.plot_tree(tree_reg, feature_names=feature_names, filled=True)
    plt.title(f'Decision Tree for Case {case_index}')
    plt.savefig(f"decision_tree_case_{case_index}.png")  # 保存为图片
    plt.show()


# 遍历六种情况，输出每个情况的最优决策并可视化
for i, case in enumerate(cases):
    optimal_decision, min_cost = optimize_case(case, i+1)
    print(f"情况 {i+1} 的最优决策: 零配件1检测: {bool(optimal_decision[0])}, 零配件2检测: {bool(optimal_decision[1])}, 成品检测: {bool(optimal_decision[2])}, 拆解: {bool(optimal_decision[3])}")
    print(f"对应的最小总成本: {min_cost:.2f}\n")
