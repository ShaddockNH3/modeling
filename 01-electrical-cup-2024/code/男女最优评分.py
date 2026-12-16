import pandas as pd
import numpy as np
from scipy.optimize import linprog

# 读取数据
all_data = pd.read_excel('ALL.xlsx')
meals_data = pd.read_excel('食堂数据.xlsx')

# 假设费用信息在 meals_data 中有一列 "费用"
# 如果没有，请根据实际情况添加费用信息
# 创建食物和费用的映射表
food_costs = {
    '小米粥': 2, '油条': 1.5, '煎鸡蛋': 1, '拌海带丝': 2, '大米饭': 3,
    '拌木耳': 2, '地三鲜': 3, '红烧肉': 5, '砂锅面': 4, '包子': 1,
    '炸鸡块': 4, '豆浆': 2, '鸡排面': 4, '鸡蛋饼': 3, '水饺': 5,
    '葡萄': 3, '香菇炒油菜': 2.5, '炒肉蒜台': 3, '茄汁沙丁鱼': 5,
    '苹果': 2
}

# 获取每种食物的主要成分和氨基酸含量
def get_food_aa_content(ingredient, portion, servings):
    food_row = all_data[all_data['主要成分'] == ingredient]
    if food_row.empty:
        return np.zeros(len(all_data.columns) - 1, dtype=float)
    aa_content = food_row.iloc[0, 1:] * portion * servings / 100
    aa_content = aa_content.astype(float)
    return aa_content.values

# 定义食谱
breakfast = [('豆浆', '黄豆', 10, 1), ('鸡排面', '小麦粉', 50, 1), ('鸡排面', '鸡肉', 40, 1), ('鸡排面', '豆油', 5, 1)]
lunch = [('鸡蛋饼', '小麦粉', 25, 1), ('鸡蛋饼', '鸡蛋', 20, 1), ('鸡蛋饼', '火腿肠', 20, 1), ('鸡蛋饼', '豆油', 5, 1),
         ('水饺', '小麦粉', 50, 1), ('水饺', '猪肉', 20, 1), ('水饺', '白菜', 40, 1), ('水饺', '豆油', 10, 1),
         ('葡萄', '葡萄', 100, 1)]
dinner = [('大米饭', '稻米', 25, 2), ('香菇炒油菜', '油菜', 50, 1), ('香菇炒油菜', '香菇', 20, 1), ('香菇炒油菜', '豆油', 5, 1),
          ('炒肉蒜台', '蒜台', 50, 1), ('炒肉蒜台', '猪肉', 30, 1), ('炒肉蒜台', '豆油', 5, 1), ('茄汁沙丁鱼', '茄汁沙丁鱼', 50, 1),
          ('苹果', '苹果', 100, 1)]

all_meals = breakfast + lunch + dinner

# 获取食谱中的所有主要成分
ingredients = [food[1] for food in all_meals]

# 获取氨基酸含量和费用
aa_contents = np.array([get_food_aa_content(food[1], food[2], food[3]) for food in all_meals])
costs = np.array([food_costs[food[0]] for food in all_meals])

# 目标1: 最大化氨基酸评分
c = -aa_contents.sum(axis=1)
result1 = linprog(c, bounds=[(0, 10)] * len(all_meals))  # 假设每种食物最多吃10份

# 目标2: 最小化费用
c = costs
result2 = linprog(c, bounds=[(0, 10)] * len(all_meals))

# 目标3: 兼顾氨基酸评分和费用
lambda_ = 0.5
c = -lambda_ * aa_contents.sum(axis=1) + (1 - lambda_) * costs
result3 = linprog(c, bounds=[(0, 10)] * len(all_meals))

# 计算膳食营养评分
def calculate_nutrition_score(result, aa_contents):
    x = result.x
    total_aa_content = (aa_contents.T * x).sum(axis=1)
    # 计算氨基酸评分（假设氨基酸在第一个8列）
    aa_scores = total_aa_content[:8] / np.array([40, 70, 55, 35, 60, 40, 10, 50])
    return aa_scores.min() * 100  # 取最小值作为评分

# 评价
score1 = calculate_nutrition_score(result1, aa_contents)
score2 = calculate_nutrition_score(result2, aa_contents)
score3 = calculate_nutrition_score(result3, aa_contents)

print(f"目标1 - 氨基酸评分最大化: 评分 = {score1}")
print(f"目标2 - 费用最经济: 评分 = {score2}")
print(f"目标3 - 兼顾氨基酸评分和费用: 评分 = {score3}")
