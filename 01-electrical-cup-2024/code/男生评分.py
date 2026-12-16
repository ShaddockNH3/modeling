import pandas as pd
import numpy as np

# 读取ALL.xlsx文件，获取食物的氨基酸含量数据
all_data = pd.read_excel('ALL.xlsx')

# 检查ALL数据格式
print("ALL.xlsx 内容:")
print(all_data.head())
print(all_data.dtypes)

# 定义每餐食谱（使用主要成分）
breakfast = [
    ('小米粥', '小米', 15, 1),
    ('油条', '小麦粉', 50, 2),
    ('油条', '豆油', 10, 2),
    ('煎鸡蛋', '鸡蛋', 50, 1),
    ('煎鸡蛋', '豆油', 10, 1),
    ('拌海带丝', '海带', 100, 1),
    ('拌海带丝', '芝麻油', 2, 1)
]

lunch = [
    ('大米饭', '稻米', 25, 4),
    ('拌木耳', '木耳', 100, 1),
    ('拌木耳', '芝麻油', 2, 1),
    ('地三鲜', '茄子', 80, 1),
    ('地三鲜', '土豆', 80, 1),
    ('地三鲜', '青椒', 10, 1),
    ('地三鲜', '豆油', 10, 1),
    ('红烧肉', '五花猪肉', 50, 1),
    ('红烧肉', '干豆腐', 50, 1),
    ('红烧肉', '豆油', 10, 1)
]

dinner = [
    ('砂锅面', '玉米面', 80, 1),
    ('砂锅面', '白菜', 20, 1),
    ('砂锅面', '油菜', 20, 1),
    ('砂锅面', '干豆腐', 10, 1),
    ('砂锅面', '豆油', 10, 1),
    ('包子', '小麦粉', 25, 1),
    ('包子', '猪肉', 15, 1),
    ('包子', '酸菜', 20, 1),
    ('包子', '豆油', 5, 1),
    ('炸鸡块', '炸鸡块', 100, 1)
]

def get_food_aa_content(ingredient, portion, servings):
    food_row = all_data[all_data['主要成分'] == ingredient]
    if food_row.empty:
        print(f"警告: 主要成分 '{ingredient}' 在 ALL.xlsx 中未找到")
        return np.zeros(len(all_data.columns) - 1, dtype=float)
    aa_content = food_row.iloc[0, 1:] * portion * servings / 100  # 假设每列是每100克含量
    aa_content = aa_content.astype(float)  # 确保氨基酸含量为浮点型
    print(f"主要成分: {ingredient}, 氨基酸含量: {aa_content.values}")
    return aa_content.values  # 返回 numpy 数组

# 计算每餐的氨基酸含量总和
def calculate_meal_aa(meal):
    meal_aa = np.zeros(len(all_data.columns) - 1, dtype=float)
    for food in meal:
        food_aa = get_food_aa_content(food[1], food[2], food[3])
        if food_aa is not None:
            meal_aa += food_aa
    return meal_aa

breakfast_aa = calculate_meal_aa(breakfast)
lunch_aa = calculate_meal_aa(lunch)
dinner_aa = calculate_meal_aa(dinner)

# 打印氨基酸含量结果以进行调试
print("早餐氨基酸含量: ", breakfast_aa)
print("午餐氨基酸含量: ", lunch_aa)
print("晚餐氨基酸含量: ", dinner_aa)

# 定义参考蛋白质氨基酸评分模式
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

# 计算氨基酸评分（AAS）
def calculate_aas(aa_content):
    aas_scores = {}
    for aa in reference_aa.keys():
        if aa in all_data.columns:
            aa_index = all_data.columns.get_loc(aa) - 1
            aas_scores[aa] = aa_content[aa_index] / reference_aa[aa]
        else:
            print(f"警告: 氨基酸 '{aa}' 在 ALL.xlsx 中未找到")
            aas_scores[aa] = 0
    # 返回最小值即为第一限制氨基酸的评分值
    return min(aas_scores.values())

breakfast_aas = calculate_aas(breakfast_aa)
lunch_aas = calculate_aas(lunch_aa)
dinner_aas = calculate_aas(dinner_aa)

print(f'早餐氨基酸评分: {breakfast_aas}')
print(f'午餐氨基酸评分: {lunch_aas}')
print(f'晚餐氨基酸评分: {dinner_aas}')
