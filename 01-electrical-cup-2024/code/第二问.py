import pandas as pd
import numpy as np
from scipy.optimize import linprog

# 读取数据
all_data = pd.read_excel('ALL.xlsx')
all_data.set_index('主要成分', inplace=True)
food_nutrition = pd.read_excel('食堂数据.xlsx')
food_nutrition.set_index('食物名称', inplace=True)

# 检查数据并填充缺失值
all_data = all_data.fillna(0)
food_nutrition = food_nutrition.fillna(0)

# 参考蛋白质氨基酸评分模式
reference_aa = {
    '异亮氨酸': 40,
    '亮氨酸': 70,
    '赖氨酸': 55,
    '含硫氨基酸': 35,
    '芳香族氨基酸': 60,
    '苏氨酸': 40,
    '色氨酸': 10,
    '缬氨酸': 50
}

def calculate_aas(aa_content, servings):
    total_aa_intake = aa_content.mul(servings, axis=0).sum(axis=0)
    reference_intake = np.array(list(reference_aa.values()))
    aa_scores = total_aa_intake / reference_intake
    score = (np.sum(total_aa_intake) / np.sum(reference_intake)) * 100
    return score

def optimize_protein(gender):
    aa_columns = list(reference_aa.keys())
    aa_content = all_data[aa_columns].reindex(food_nutrition.index).fillna(0)

    c = -np.ones(len(food_nutrition))

    if gender == '男':
        daily_needs = {
            '蛋白质/g': (55, 75),  # 设置范围
            '能量/kcal': (2200, 2600),
            '脂肪/g': (60, 80),
            '碳水化合物/g': (270, 330)
        }
    else:
        daily_needs = {
            '蛋白质/g': (45, 65),  # 设置范围
            '能量/kcal': (1700, 2100),
            '脂肪/g': (50, 70),
            '碳水化合物/g': (220, 280)
        }

    A_ub = [
        food_nutrition['蛋白质/g'].values,
        food_nutrition['能量/kcal'].values,
        food_nutrition['脂肪/g'].values,
        food_nutrition['碳水化合物/g'].values
    ]
    b_ub = [upper for _, upper in daily_needs.values()]

    A_eq = [
        food_nutrition['蛋白质/g'].values,
        food_nutrition['能量/kcal'].values,
        food_nutrition['脂肪/g'].values,
        food_nutrition['碳水化合物/g'].values
    ]
    b_eq = [lower for lower, _ in daily_needs.values()]

    x_bounds = [(0, None) for _ in range(len(food_nutrition))]

    print("目标函数:", c)
    print("约束矩阵 (不等式):", A_ub)
    print("约束向量 (不等式):", b_ub)
    print("约束矩阵 (等式):", A_eq)
    print("约束向量 (等式):", b_eq)
    print("变量边界:", x_bounds)

    result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=x_bounds, method='highs')

    if result.success:
        servings = result.x
        optimized_diet = pd.DataFrame({
            '主要成分': food_nutrition.index,
            '摄入量/克': servings,
            '蛋白质/g': food_nutrition['蛋白质/g'] * servings,
            '能量/kcal': food_nutrition['能量/kcal'] * servings,
            '脂肪/g': food_nutrition['脂肪/g'] * servings,
            '碳水化合物/g': food_nutrition['碳水化合物/g'] * servings,
            '费用/元': food_nutrition['费用/元'] * servings
        })
        aa_score = calculate_aas(aa_content, servings)
        return optimized_diet, aa_score
    else:
        print("优化失败: ", result.message)
        return None, 0

# 进行优化
diet_protein_male, score_male = optimize_protein('男')
diet_protein_female, score_female = optimize_protein('女')

print("男生蛋白质优化日食谱:")
print(diet_protein_male)
print("男生蛋白质优化评分:", score_male)
print("女生蛋白质优化日食谱:")
print(diet_protein_female)
print("女生蛋白质优化评分:", score_female)

def optimize_cost(gender):
    c = food_nutrition['费用/元'].values

    if gender == '男':
        daily_needs = {
            '蛋白质/g': (55, 75),  # 设置范围
            '能量/kcal': (2200, 2600),
            '脂肪/g': (60, 80),
            '碳水化合物/g': (270, 330)
        }
    else:
        daily_needs = {
            '蛋白质/g': (45, 65),  # 设置范围
            '能量/kcal': (1700, 2100),
            '脂肪/g': (50, 70),
            '碳水化合物/g': (220, 280)
        }

    A_ub = [
        food_nutrition['蛋白质/g'].values,
        food_nutrition['能量/kcal'].values,
        food_nutrition['脂肪/g'].values,
        food_nutrition['碳水化合物/g'].values
    ]
    b_ub = [upper for _, upper in daily_needs.values()]

    A_eq = [
        food_nutrition['蛋白质/g'].values,
        food_nutrition['能量/kcal'].values,
        food_nutrition['脂肪/g'].values,
        food_nutrition['碳水化合物/g'].values
    ]
    b_eq = [lower for lower, _ in daily_needs.values()]

    x_bounds = [(0, None) for _ in range(len(food_nutrition))]

    print("目标函数:", c)
    print("约束矩阵 (不等式):", A_ub)
    print("约束向量 (不等式):", b_ub)
    print("约束矩阵 (等式):", A_eq)
    print("约束向量 (等式):", b_eq)
    print("变量边界:", x_bounds)

    result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=x_bounds, method='highs')

    if result.success:
        servings = result.x
        optimized_diet = pd.DataFrame({
            '主要成分': food_nutrition.index,
            '摄入量/克': servings,
            '蛋白质/g': food_nutrition['蛋白质/g'] * servings,
            '能量/kcal': food_nutrition['能量/kcal'] * servings,
            '脂肪/g': food_nutrition['脂肪/g'] * servings,
            '碳水化合物/g': food_nutrition['碳水化合物/g'] * servings,
            '费用/元': food_nutrition['费用/元'] * servings
        })
        return optimized_diet
    else:
        print("优化失败: ", result.message)
        return None

# 进行优化
diet_cost_male = optimize_cost('男')
diet_cost_female = optimize_cost('女')

print("男生费用优化日食谱:")
print(diet_cost_male)
print("女生费用优化日食谱:")
print(diet_cost_female)

def evaluate_diet(diet):
    if diet is None:
        return {
            '总蛋白质/g': 0,
            '总能量/kcal': 0,
            '总脂肪/g': 0,
            '总碳水化合物/g': 0,
            '总费用/元': 0,
            '氨基酸评分': 0
        }

    total_protein = diet['蛋白质/g'].sum()
    total_calories = diet['能量/kcal'].sum()
    total_fat = diet['脂肪/g'].sum()
    total_carbs = diet['碳水化合物/g'].sum()
    total_cost = diet['费用/元'].sum()
    aa_columns = list(reference_aa.keys())
    aa_content = all_data[aa_columns].reindex(diet.index).fillna(0)
    aa_score = calculate_aas(aa_content, diet['摄入量/克'])

    return {
        '总蛋白质/g': total_protein,
        '总能量/kcal': total_calories,
        '总脂肪/g': total_fat,
        '总碳水化合物/g': total_carbs,
        '总费用/元': total_cost,
        '氨基酸评分': aa_score
    }

# 评价食谱
evaluation_protein_male = evaluate_diet(diet_protein_male)
evaluation_protein_female = evaluate_diet(diet_protein_female)
evaluation_cost_male = evaluate_diet(diet_cost_male)
evaluation_cost_female = evaluate_diet(diet_cost_female)

print("男生费用优化营养评价:", evaluation_cost_male)
print("女生费用优化营养评价:", evaluation_cost_female)

comparison = pd.DataFrame({
    '指标': ['总蛋白质/g', '总能量/kcal', '总脂肪/g', '总碳水化合物/g', '总费用/元', '氨基酸评分'],
    '男生蛋白质优化': [evaluation_protein_male[key] for key in evaluation_protein_male],
    '男生费用优化': [evaluation_cost_male[key] for key in evaluation_cost_male],
    '女生蛋白质优化': [evaluation_protein_female[key] for key in evaluation_protein_female],
    '女生费用优化': [evaluation_cost_female[key] for key in evaluation_cost_female]
})

print("比较分析:")
print(comparison)
