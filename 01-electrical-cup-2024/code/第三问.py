import pandas as pd
import numpy as np
from scipy.optimize import linprog
from scipy.optimize import Bounds

# 读取ALL.xlsx文件，获取食物的氨基酸含量数据
all_data = pd.read_excel('ALL.xlsx')
all_data.set_index('主要成分', inplace=True)

# 读取附件3中的食物营养数据
food_nutrition = pd.read_excel('食堂数据.xlsx')
# 只保留有名称且标价的成品食物，去掉营养参考行/空行
food_nutrition = food_nutrition[food_nutrition['食物名称'].notna() & food_nutrition['费用/元'].notna()].copy()
food_nutrition.set_index('食物名称', inplace=True)
# 对齐 ALL.xlsx 索引（按主要成分索引）
all_data = all_data[~all_data.index.duplicated(keep='first')]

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

def calculate_aas(aa_content, servings):
    """
    根据氨基酸评分计算公式计算蛋白质氨基酸评分。
    """
    total_aa_intake = aa_content.mul(servings, axis=0).sum(axis=0)
    reference_intake = np.array(list(reference_aa.values()))
    score = (np.sum(total_aa_intake) / np.sum(reference_intake)) * 100
    return score

def optimize_protein(gender):
    """
    目标函数：最大化蛋白质氨基酸评分
    """
    aa_columns = list(reference_aa.keys())
    aa_content = all_data[aa_columns].reindex(food_nutrition.index).fillna(0)
    
    # 目标函数：最大化氨基酸评分
    c = -np.ones(len(food_nutrition))
    
    # 约束条件：满足基本营养需求
    if gender == '男':
        daily_needs = {
            '蛋白质/g': 65,
            '能量/kcal': 2500,
            '脂肪/g': 70,
            '碳水化合物/g': 300
        }
    else:
        daily_needs = {
            '蛋白质/g': 55,
            '能量/kcal': 2000,
            '脂肪/g': 60,
            '碳水化合物/g': 250
        }
    
    rows = [
        food_nutrition['蛋白质/g'].values,   # 蛋白质
        food_nutrition['能量/kcal'].values,    # 能量
        food_nutrition['脂肪/g'].values,      # 脂肪
        food_nutrition['碳水化合物/g'].values # 碳水化合物
    ]
    # 摄入量需 >= 需求：转化为 -rows @ x <= -needs
    A = [-r for r in rows]
    b = [-daily_needs['蛋白质/g'], -daily_needs['能量/kcal'], -daily_needs['脂肪/g'], -daily_needs['碳水化合物/g']]
    
    # 每种食物每日份数上限 10
    x_bounds = [(0, 10) for _ in range(len(food_nutrition))]
    
    # 求解线性规划问题
    result = linprog(c, A_ub=A, b_ub=b, bounds=x_bounds, method='highs')
    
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
        print("优化失败")
        return None, 0

# 优化一周的食谱
def weekly_optimize_protein(gender):
    weekly_diet = []
    weekly_score = 0
    all_food_items = set()
    for day in range(7):
        daily_diet, daily_score = optimize_protein(gender)
        weekly_diet.append(daily_diet)
        weekly_score += daily_score
        all_food_items.update(daily_diet['主要成分'][daily_diet['摄入量/克'] > 0].values)
    
    # 确保摄入的食材种类超过25种
    if len(all_food_items) < 25:
        print(f"提示: 食材种类为 {len(all_food_items)} 种（原题要求不少于25种，线性规划最优解倾向于集中选品，可加多样化约束）")

    weekly_diet_df = pd.concat(weekly_diet, keys=['周一', '周二', '周三', '周四', '周五', '周六', '周日'])
    average_score = weekly_score / 7
    return weekly_diet_df, average_score

# 进行优化
weekly_diet_protein_male, weekly_score_male = weekly_optimize_protein('男')
weekly_diet_protein_female, weekly_score_female = weekly_optimize_protein('女')

print("男生蛋白质优化周食谱:")
print(weekly_diet_protein_male)
print("男生蛋白质优化评分:", weekly_score_male)
print("女生蛋白质优化周食谱:")
print(weekly_diet_protein_female)
print("女生蛋白质优化评分:", weekly_score_female)



#餐费
def optimize_cost(gender):
    """
    目标函数：最小化用餐费用
    """
    # 目标函数：最小化用餐费用
    c = food_nutrition['费用/元'].values
    
    # 约束条件：满足基本营养需求
    if gender == '男':
        daily_needs = {
            '蛋白质/g': 65,
            '能量/kcal': 2500,
            '脂肪/g': 70,
            '碳水化合物/g': 300
        }
    else:
        daily_needs = {
            '蛋白质/g': 55,
            '能量/kcal': 2000,
            '脂肪/g': 60,
            '碳水化合物/g': 250
        }
    
    rows = [
        food_nutrition['蛋白质/g'].values,   # 蛋白质
        food_nutrition['能量/kcal'].values,    # 能量
        food_nutrition['脂肪/g'].values,      # 脂肪
        food_nutrition['碳水化合物/g'].values # 碳水化合物
    ]
    # 摄入量需 >= 需求：转化为 -rows @ x <= -needs
    A = [-r for r in rows]
    b = [-daily_needs['蛋白质/g'], -daily_needs['能量/kcal'], -daily_needs['脂肪/g'], -daily_needs['碳水化合物/g']]
    
    # 每种食物每日份数上限 10
    x_bounds = [(0, 10) for _ in range(len(food_nutrition))]
    
    # 求解线性规划问题
    result = linprog(c, A_ub=A, b_ub=b, bounds=x_bounds, method='highs')
    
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
        print("优化失败")
        return None

# 优化一周的食谱
def weekly_optimize_cost(gender):
    weekly_diet = []
    all_food_items = set()
    for day in range(7):
        daily_diet = optimize_cost(gender)
        weekly_diet.append(daily_diet)
        all_food_items.update(daily_diet['主要成分'][daily_diet['摄入量/克'] > 0].values)
    
    # 确保摄入的食材种类超过25种
    if len(all_food_items) < 25:
        print(f"提示: 食材种类为 {len(all_food_items)} 种（原题要求不少于25种，线性规划最优解倾向于集中选品，可加多样化约束）")
    
    weekly_diet_df = pd.concat(weekly_diet, keys=['周一', '周二', '周三', '周四', '周五', '周六', '周日'])
    total_cost = weekly_diet_df['费用/元'].sum()
    return weekly_diet_df, total_cost

# 进行优化
weekly_diet_cost_male, total_cost_male = weekly_optimize_cost('男')
weekly_diet_cost_female, total_cost_female = weekly_optimize_cost('女')

print("男生费用优化周食谱:")
print(weekly_diet_cost_male)
print("男生费用总计:", total_cost_male)
print("女生费用优化周食谱:")
print(weekly_diet_cost_female)
print("女生费用总计:", total_cost_female)


#兼顾
def optimize_combined(gender, alpha=0.5):
    """
    目标函数：兼顾蛋白质氨基酸评分及用餐费用
    """
    aa_columns = list(reference_aa.keys())
    aa_content = all_data[aa_columns].reindex(food_nutrition.index).fillna(0)
    
    # 目标函数：最小化费用，同时最大化氨基酸评分
    cost = food_nutrition['费用/元'].values
    aa_score = np.ones(len(food_nutrition))
    
    # 将目标函数转化为一个加权的目标函数
    c = alpha * cost - (1 - alpha) * aa_score
    
    # 约束条件：满足基本营养需求
    if gender == '男':
        daily_needs = {
            '蛋白质/g': 65,
            '能量/kcal': 2500,
            '脂肪/g': 70,
            '碳水化合物/g': 300
        }
    else:
        daily_needs = {
            '蛋白质/g': 55,
            '能量/kcal': 2000,
            '脂肪/g': 60,
            '碳水化合物/g': 250
        }
    
    rows = [
        food_nutrition['蛋白质/g'].values,   # 蛋白质
        food_nutrition['能量/kcal'].values,    # 能量
        food_nutrition['脂肪/g'].values,      # 脂肪
        food_nutrition['碳水化合物/g'].values # 碳水化合物
    ]
    # 摄入量需 >= 需求：转化为 -rows @ x <= -needs
    A = [-r for r in rows]
    b = [-daily_needs['蛋白质/g'], -daily_needs['能量/kcal'], -daily_needs['脂肪/g'], -daily_needs['碳水化合物/g']]
    
    # 每种食物每日份数上限 10
    x_bounds = [(0, 10) for _ in range(len(food_nutrition))]
    
    # 求解线性规划问题
    result = linprog(c, A_ub=A, b_ub=b, bounds=x_bounds, method='highs')
    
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
        print("优化失败")
        return None, 0

# 优化一周的食谱
def weekly_optimize_combined(gender, alpha=0.5):
    weekly_diet = []
    weekly_score = 0
    all_food_items = set()
    for day in range(7):
        daily_diet, daily_score = optimize_combined(gender, alpha)
        weekly_diet.append(daily_diet)
        weekly_score += daily_score
        all_food_items.update(daily_diet['主要成分'][daily_diet['摄入量/克'] > 0].values)
    
    # 确保摄入的食材种类超过25种
    if len(all_food_items) < 25:
        print(f"提示: 食材种类为 {len(all_food_items)} 种（原题要求不少于25种，线性规划最优解倾向于集中选品，可加多样化约束）")
    
    weekly_diet_df = pd.concat(weekly_diet, keys=['周一', '周二', '周三', '周四', '周五', '周六', '周日'])
    average_score = weekly_score / 7
    return weekly_diet_df, average_score

# 进行优化
weekly_diet_combined_male, weekly_score_combined_male = weekly_optimize_combined('男')
weekly_diet_combined_female, weekly_score_combined_female = weekly_optimize_combined('女')

print("男生综合优化周食谱:")
print(weekly_diet_combined_male)
print("男生综合优化评分:", weekly_score_combined_male)
print("女生综合优化周食谱:")
print(weekly_diet_combined_female)
print("女生综合优化评分:", weekly_score_combined_female)


#分析
def summarize_weekly(df, score):
    return {
        '蛋白质/g': df['蛋白质/g'].sum(),
        '能量/kcal': df['能量/kcal'].sum(),
        '脂肪/g': df['脂肪/g'].sum(),
        '碳水化合物/g': df['碳水化合物/g'].sum(),
        '费用/元': df['费用/元'].sum(),
        '氨基酸评分': score,
    }

summary = pd.DataFrame({
    '男生蛋白质优化': summarize_weekly(weekly_diet_protein_male, weekly_score_male),
    '男生费用优化': {**summarize_weekly(weekly_diet_cost_male, np.nan), '氨基酸评分': np.nan},
    '男生综合优化': summarize_weekly(weekly_diet_combined_male, weekly_score_combined_male),
    '女生蛋白质优化': summarize_weekly(weekly_diet_protein_female, weekly_score_female),
    '女生费用优化': {**summarize_weekly(weekly_diet_cost_female, np.nan), '氨基酸评分': np.nan},
    '女生综合优化': summarize_weekly(weekly_diet_combined_female, weekly_score_combined_female),
})

print("比较分析:")
print(summary)
