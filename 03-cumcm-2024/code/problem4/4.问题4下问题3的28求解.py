import random
import numpy as np
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt
from sklearn import tree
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


# 引入误差的次品率，通过正态分布模拟
def apply_defect_rate_with_error(defect_rate, error_range=0.06269088936839551):
    # 使用正态分布进行浮动模拟
    return np.random.normal(defect_rate, error_range / 2)


# 计算全概率贝叶斯公式的概率
def bayesian_final_defect_rate(semi_products, final_product_defect_rate, error_range=0.02):
    total_defect_rate = 1
    for sp in semi_products:
        sp_defect_rate = apply_defect_rate_with_error(sp.defect_rate, error_range)
        total_defect_rate *= (1 - sp_defect_rate)
    final_defect_rate = apply_defect_rate_with_error(final_product_defect_rate, error_range)
    total_defect_rate *= (1 - final_defect_rate)
    return 1 - total_defect_rate


# 计算总成本函数，加入误差
def calculate_total_cost(case, detect_part1=True, detect_part2=True, detect_part3=True,
                         detect_part4=True, detect_part5=True, detect_part6=True,
                         detect_part7=True, detect_part8=True,
                         detect_semi1=True, detect_semi2=True, detect_semi3=True,
                         detect_final=True, disassemble=True, error_range=0.02):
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
    part1_defect = apply_defect_rate_with_error(part1.defect_rate, error_range)
    part2_defect = apply_defect_rate_with_error(part2.defect_rate, error_range)
    part3_defect = apply_defect_rate_with_error(part3.defect_rate, error_range)
    part4_defect = apply_defect_rate_with_error(part4.defect_rate, error_range)
    part5_defect = apply_defect_rate_with_error(part5.defect_rate, error_range)
    part6_defect = apply_defect_rate_with_error(part6.defect_rate, error_range)
    part7_defect = apply_defect_rate_with_error(part7.defect_rate, error_range)
    part8_defect = apply_defect_rate_with_error(part8.defect_rate, error_range)

    # 半成品次品率的计算
    semi1_defect = 1 - ((1 - part1_defect) * (1 - part2_defect) * (1 - part3_defect))
    semi2_defect = 1 - ((1 - part4_defect) * (1 - part5_defect) * (1 - part6_defect))
    semi3_defect = 1 - ((1 - part7_defect) * (1 - part8_defect))

    # 判断零配件是否合格
    semi1_pass = random.random() > semi1_defect
    semi2_pass = random.random() > semi2_defect
    semi3_pass = random.random() > semi3_defect

    # 如果有任何一个半成品不合格，成品必定不合格
    if not semi1_pass or not semi2_pass or not semi3_pass:
        final_pass = False
    else:
        # 如果半成品都合格，成品根据其次品率决定是否合格
        final_defect = bayesian_final_defect_rate([semi1, semi2, semi3], final_product.defect_rate, error_range)
        final_pass = random.random() > final_defect

    # 计算检测成本
    detection_cost = 0
    if detect_part1:
        detection_cost += part1.detection_cost
    if detect_part2:
        detection_cost += part2.detection_cost
    if detect_part3:
        detection_cost += part3.detection_cost
    if detect_part4:
        detection_cost += part4.detection_cost
    if detect_part5:
        detection_cost += part5.detection_cost
    if detect_part6:
        detection_cost += part6.detection_cost
    if detect_part7:
        detection_cost += part7.detection_cost
    if detect_part8:
        detection_cost += part8.detection_cost
    if detect_semi1:
        detection_cost += semi1.detection_cost
    if detect_semi2:
        detection_cost += semi2.detection_cost
    if detect_semi3:
        detection_cost += semi3.detection_cost
    if detect_final:
        detection_cost += final_product.detection_cost

    # 计算装配成本
    assemble_cost = semi1.assemble_cost + semi2.assemble_cost + semi3.assemble_cost + final_product.assemble_cost

    # 计算市场调换损失
    market_loss = 0
    if not final_pass and not detect_final:
        market_loss = final_product.exchange_loss * (1 - final_pass)

    # 计算拆解费用或报废损失
    disassemble_cost = 0
    if not final_pass:
        if disassemble:
            disassemble_cost = final_product.disassemble_cost + semi1.disassemble_cost + semi2.disassemble_cost + semi3.disassemble_cost
        else:
            scrap_cost = final_product.assemble_cost * (1 - final_pass)
            disassemble_cost = scrap_cost

    total_cost = detection_cost + assemble_cost + market_loss + disassemble_cost
    return total_cost


# 生成数据集的函数（并行处理）
def generate_simulation_data(case, num_samples=1000, error_range=0.02):
    def generate_sample():
        X = []
        y = []
        for detect_part1 in [True, False]:
            for detect_part2 in [True, False]:
                for detect_part3 in [True, False]:
                    for detect_part4 in [True, False]:
                        for detect_part5 in [True, False]:
                            for detect_part6 in [True, False]:
                                for detect_part7 in [True, False]:
                                    for detect_part8 in [True, False]:
                                        for detect_semi1 in [True, False]:
                                            for detect_semi2 in [True, False]:
                                                for detect_semi3 in [True, False]:
                                                    for detect_final in [True, False]:
                                                        for disassemble in [True, False]:
                                                            total_cost = calculate_total_cost(
                                                                case, detect_part1, detect_part2, detect_part3,
                                                                detect_part4, detect_part5, detect_part6,
                                                                detect_part7, detect_part8,
                                                                detect_semi1, detect_semi2, detect_semi3,
                                                                detect_final, disassemble, error_range)
                                                            X.append([detect_part1, detect_part2, detect_part3,
                                                                      detect_part4, detect_part5, detect_part6,
                                                                      detect_part7, detect_part8,
                                                                      detect_semi1, detect_semi2, detect_semi3,
                                                                      detect_final, disassemble])
                                                            y.append(total_cost)
        return np.array(X), np.array(y)

    # 使用 joblib 并行生成数据
    results = Parallel(n_jobs=-1)(delayed(generate_sample)() for _ in range(num_samples))

    # 合并结果
    X = np.vstack([r[0] for r in results])
    y = np.hstack([r[1] for r in results])

    return X, y


# 表2的生产情况
case3 = {
    "零配件1": Part(0.10, 2, 1),
    "零配件2": Part(0.10, 8, 1),
    "零配件3": Part(0.10, 12, 2),
    "零配件4": Part(0.10, 2, 1),
    "零配件5": Part(0.10, 6, 1),
    "零配件6": Part(0.10, 8, 1),
    "零配件7": Part(0.10, 6, 1),
    "零配件8": Part(0.10, 2, 1),
    "半成品1": SemiProduct(0.10, 3, 2, 5),
    "半成品2": SemiProduct(0.10, 3, 1, 2),
    "半成品3": SemiProduct(0.10, 3, 2, 5),
    "成品": FinalProduct(0.10, 3, 4, 50, 10, 10),
}

# 生成数据
X, y = generate_simulation_data(case3)

# 使用决策树训练模型
model = DecisionTreeRegressor()
model.fit(X, y)

# 可视化决策树
plt.figure(figsize=(20, 10))
tree.plot_tree(model, filled=True, feature_names=[
    'Detect Part 1', 'Detect Part 2', 'Detect Part 3',
    'Detect Part 4', 'Detect Part 5', 'Detect Part 6',
    'Detect Part 7', 'Detect Part 8',
    'Detect Semi 1', 'Detect Semi 2', 'Detect Semi 3',
    'Detect Final', 'Disassemble'])
plt.show()
