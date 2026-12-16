# problem3_ga.py
# 问题三：利用无人机FY1投放3枚烟幕干扰弹实施对M1的干扰
# 使用遗传算法优化8个维度的变量

import numpy as np
import random
import time
import pandas as pd
from typing import List, Tuple

# --- 1. 初始化战场参数 ---
G = 9.8
P_M1_START = np.array([20000.0, 0.0, 2000.0])
V_M1_SPEED = 300.0
P_FY1_START = np.array([17800.0, 0.0, 1800.0])
P_FAKE_TARGET = np.array([0.0, 0.0, 0.0])
R_SMOKE = 10.0
V_SINK_SPEED = 3.0
T_SMOKE_DURATION = 20.0

# 圆柱体参数
R_CYLINDER = 7.0
H_CYLINDER = 10.0
P_CYLINDER_BASE_CENTER = np.array([0.0, 200.0, 0.0])
P_TRUE_TARGET_CENTER = P_CYLINDER_BASE_CENTER + np.array([0, 0, H_CYLINDER / 2])  # 质心

# --- 2. 全流程矢量化优化的评估函数 ---
def calculate_total_shielding_time_vectorized_v2(strategy):
    """
    部分矢量化版本：统一时间网格 + 矢量化距离计算
    strategy: [flight_angle_deg, flight_speed, t_drop1, t_fuse1, t_drop2, t_fuse2, t_drop3, t_fuse3]
    """
    flight_angle_deg, flight_speed, t_drop1, t_fuse1, t_drop2, t_fuse2, t_drop3, t_fuse3 = strategy

    # 验证约束条件
    if not (70 <= flight_speed <= 140):
        return 0.0
    if not (t_drop2 >= t_drop1 + 1.0):
        return 0.0
    if not (t_drop3 >= t_drop2 + 1.0):
        return 0.0
    if any(t < 0 for t in [t_drop1, t_fuse1, t_drop2, t_fuse2, t_drop3, t_fuse3]):
        return 0.0

    # 计算飞行方向和导弹运动
    flight_angle_rad = np.deg2rad(flight_angle_deg)
    dir_fy1 = np.array([np.cos(flight_angle_rad), np.sin(flight_angle_rad), 0])
    v_fy1_vector = dir_fy1 * flight_speed
    dir_m1 = (P_FAKE_TARGET - P_M1_START) / np.linalg.norm(P_FAKE_TARGET - P_M1_START)
    v_m1_vector = dir_m1 * V_M1_SPEED

    # 计算导弹撞击时间
    t_impact = np.linalg.norm(P_FAKE_TARGET - P_M1_START) / V_M1_SPEED

    # 计算3枚烟幕弹的参数
    smoke_bombs = [(t_drop1, t_fuse1), (t_drop2, t_fuse2), (t_drop3, t_fuse3)]

    # 计算每枚烟幕弹的起爆参数
    bomb_params = []
    for t_drop, t_fuse in smoke_bombs:
        p_drop = P_FY1_START + v_fy1_vector * t_drop
        p_detonation = p_drop + v_fy1_vector * t_fuse - np.array([0, 0, 0.5 * G * (t_fuse**2)])
        t_detonation_start = t_drop + t_fuse
        t_smoke_end = t_detonation_start + T_SMOKE_DURATION

        if t_detonation_start < t_impact:
            bomb_params.append((p_detonation, t_detonation_start, min(t_smoke_end, t_impact)))

    if not bomb_params:
        return 0.0

    # 找到总的时间范围
    all_start_times = [params[1] for params in bomb_params]
    all_end_times = [params[2] for params in bomb_params]
    t_sim_start = min(all_start_times)
    t_sim_end = max(all_end_times)

    # 矢量化：创建统一时间网格
    dt = 0.01
    t_array = np.arange(t_sim_start, t_sim_end, dt)
    n_times = len(t_array)

    if n_times == 0:
        return 0.0

    # 矢量化：计算所有时间点的导弹位置
    p_missile_array = P_M1_START[np.newaxis, :] + v_m1_vector[np.newaxis, :] * t_array[:, np.newaxis]  # (N, 3)

    # 初始化遮蔽标志数组
    is_shielded_array = np.zeros(n_times, dtype=bool)

    # 对每枚烟幕弹进行矢量化计算
    for p_detonation, t_detonation_start, t_smoke_end in bomb_params:
        # 找到此烟幕弹的有效时间范围
        valid_mask = (t_array >= t_detonation_start) & (t_array < t_smoke_end)
        if not np.any(valid_mask):
            continue

        # 计算有效时间点的烟幕中心位置（矢量化）
        time_since_detonation = t_array[valid_mask] - t_detonation_start
        p_smoke_centers = p_detonation[np.newaxis, :] - np.array([0, 0, V_SINK_SPEED])[np.newaxis, :] * time_since_detonation[:, np.newaxis]  # (M, 3)

        # 矢量化距离计算
        p_missile_valid = p_missile_array[valid_mask]  # (M, 3)

        # A = p_missile, B = P_TRUE_TARGET_CENTER, P = p_smoke_center
        AB = P_TRUE_TARGET_CENTER[np.newaxis, :] - p_missile_valid  # (M, 3)
        AP = p_smoke_centers - p_missile_valid  # (M, 3)

        len_sq_AB = np.sum(AB**2, axis=1)  # (M,)
        valid_distance_mask = len_sq_AB >= 1e-9

        if not np.any(valid_distance_mask):
            continue

        # 计算投影参数（矢量化）
        t_proj = np.zeros(len(AB))
        t_proj[valid_distance_mask] = np.sum(AP[valid_distance_mask] * AB[valid_distance_mask], axis=1) / len_sq_AB[valid_distance_mask]

        # 计算距离平方（矢量化）
        dist_sq = np.zeros(len(AB))

        # t_proj < 0 的情况
        mask_before = valid_distance_mask & (t_proj < 0)
        if np.any(mask_before):
            dist_sq[mask_before] = np.sum(AP[mask_before]**2, axis=1)

        # t_proj > 1 的情况
        mask_after = valid_distance_mask & (t_proj > 1)
        if np.any(mask_after):
            PB = P_TRUE_TARGET_CENTER[np.newaxis, :] - p_smoke_centers[mask_after]
            dist_sq[mask_after] = np.sum(PB**2, axis=1)

        # 0 <= t_proj <= 1 的情况
        mask_between = valid_distance_mask & (t_proj >= 0) & (t_proj <= 1)
        if np.any(mask_between):
            dist_sq[mask_between] = (np.sum(AP[mask_between]**2, axis=1) -
                                   t_proj[mask_between]**2 * len_sq_AB[mask_between])

        # 判断是否被遮蔽（矢量化）
        bomb_shielded = dist_sq <= R_SMOKE**2

        # 更新总遮蔽数组（逻辑或操作）
        is_shielded_array[valid_mask] |= bomb_shielded

    # 计算总遮蔽时间
    total_effective_time = np.sum(is_shielded_array) * dt

    return total_effective_time

# 为了兼容性，保留原函数名
def calculate_total_shielding_time(strategy):
    return calculate_total_shielding_time_vectorized_v2(strategy)

# --- 3. 遗传算法实现 ---
class GeneticAlgorithm:
    def __init__(self, pop_size=100, generations=200, mutation_rate=0.1, crossover_rate=0.8):
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate

        # 变量边界 [flight_angle, flight_speed, t_drop1, t_fuse1, t_drop2, t_fuse2, t_drop3, t_fuse3]
        # 策略1：时间重叠策略 - 让3枚烟幕弹的有效时间尽可能重叠
        # 策略2：时间连续策略 - 让3枚烟幕弹形成连续的遮蔽链
        self.bounds = [
            (170, 190),    # flight_angle_deg (聚焦Q2最优角度附近)
            (70, 140),      # flight_speed (聚焦Q2最优速度附近)
            (0, 2),        # t_drop1 (第1枚早期投放)
            (2, 4),        # t_fuse1 (基于Q2最优引信时间)
            (1, 3),        # t_drop2 (第2枚紧随其后，保持1s间隔)
            (2, 4),        # t_fuse2 (类似引信时间)
            (2, 4),        # t_drop3 (第3枚继续跟进)
            (2, 4)         # t_fuse3 (类似引信时间)
        ]

    def create_individual(self):
        """创建一个个体"""
        individual = []
        for i, (low, high) in enumerate(self.bounds):
            individual.append(random.uniform(low, high))

        # 确保时间约束
        individual[4] = max(individual[4], individual[2] + 1.0)  # t_drop2 >= t_drop1 + 1
        individual[6] = max(individual[6], individual[4] + 1.0)  # t_drop3 >= t_drop2 + 1

        return individual

    def create_population(self):
        """创建初始种群"""
        return [self.create_individual() for _ in range(self.pop_size)]

    def evaluate_fitness(self, individual):
        """计算个体适应度"""
        try:
            return calculate_total_shielding_time(individual)
        except:
            return 0.0

    def tournament_selection(self, population, fitness_scores, tournament_size=3):
        """锦标赛选择"""
        selected = []
        for _ in range(len(population)):
            tournament_indices = random.sample(range(len(population)), tournament_size)
            tournament_fitness = [fitness_scores[i] for i in tournament_indices]
            winner_index = tournament_indices[np.argmax(tournament_fitness)]
            selected.append(population[winner_index].copy())
        return selected

    def crossover(self, parent1, parent2):
        """交叉操作"""
        if random.random() > self.crossover_rate:
            return parent1.copy(), parent2.copy()

        child1, child2 = parent1.copy(), parent2.copy()
        crossover_point = random.randint(1, len(parent1) - 1)

        child1[crossover_point:], child2[crossover_point:] = parent2[crossover_point:], parent1[crossover_point:]

        # 修正时间约束
        for child in [child1, child2]:
            child[4] = max(child[4], child[2] + 1.0)
            child[6] = max(child[6], child[4] + 1.0)

        return child1, child2

    def mutate(self, individual):
        """变异操作"""
        mutated = individual.copy()
        for i in range(len(mutated)):
            if random.random() < self.mutation_rate:
                low, high = self.bounds[i]
                mutated[i] = random.uniform(low, high)

        # 修正时间约束
        mutated[4] = max(mutated[4], mutated[2] + 1.0)
        mutated[6] = max(mutated[6], mutated[4] + 1.0)

        return mutated

    def optimize(self):
        """执行遗传算法优化"""
        print("开始遗传算法优化...")
        print(f"种群大小: {self.pop_size}, 迭代代数: {self.generations}")

        # 初始化种群
        population = self.create_population()
        best_fitness_history = []
        avg_fitness_history = []

        for generation in range(self.generations):
            # 计算适应度
            fitness_scores = [self.evaluate_fitness(ind) for ind in population]

            # 记录统计信息
            best_fitness = max(fitness_scores)
            avg_fitness = np.mean(fitness_scores)
            best_fitness_history.append(best_fitness)
            avg_fitness_history.append(avg_fitness)

            if generation % 20 == 0 or generation == self.generations - 1:
                print(f"第 {generation+1} 代: 最佳适应度 = {best_fitness:.4f}, 平均适应度 = {avg_fitness:.4f}")

            # 选择
            selected_population = self.tournament_selection(population, fitness_scores)

            # 交叉和变异
            new_population = []
            for i in range(0, len(selected_population), 2):
                parent1 = selected_population[i]
                parent2 = selected_population[(i + 1) % len(selected_population)]

                child1, child2 = self.crossover(parent1, parent2)
                child1 = self.mutate(child1)
                child2 = self.mutate(child2)

                new_population.extend([child1, child2])

            population = new_population[:self.pop_size]

        # 返回最佳解
        final_fitness_scores = [self.evaluate_fitness(ind) for ind in population]
        best_index = np.argmax(final_fitness_scores)
        best_individual = population[best_index]
        best_fitness = final_fitness_scores[best_index]

        return best_individual, best_fitness, best_fitness_history, avg_fitness_history

# --- 4. 输出结果（按照result1.xlsx格式） ---
def print_results_in_excel_format(best_strategy, best_fitness):
    """按照result1.xlsx格式输出结果"""
    flight_angle_deg, flight_speed, t_drop1, t_fuse1, t_drop2, t_fuse2, t_drop3, t_fuse3 = best_strategy

    # 计算各烟幕弹的关键参数
    flight_angle_rad = np.deg2rad(flight_angle_deg)
    dir_fy1 = np.array([np.cos(flight_angle_rad), np.sin(flight_angle_rad), 0])
    v_fy1_vector = dir_fy1 * flight_speed

    def get_pos_drone(t):
        return P_FY1_START + v_fy1_vector * t

    # 计算每枚烟幕弹的单独遮蔽时间
    individual_times = []
    smoke_params = [(t_drop1, t_fuse1), (t_drop2, t_fuse2), (t_drop3, t_fuse3)]

    for t_drop, t_fuse in smoke_params:
        # 为单个烟幕弹计算遮蔽时间
        single_bomb_time = calculate_single_bomb_shielding_time(
            [flight_angle_deg, flight_speed, t_drop, t_fuse]
        )
        individual_times.append(single_bomb_time)

    print("\n" + "="*150)
    print("问题三结果输出（按照result1.xlsx格式）")
    print("="*150)

    # 打印表头
    headers = [
        "无人机运动方向", "无人机运动速度 (m/s)", "烟幕干扰弹编号",
        "烟幕干扰弹投放点的x坐标 (m)", "烟幕干扰弹投放点的y坐标 (m)", "烟幕干扰弹投放点的z坐标 (m)",
        "烟幕干扰弹起爆点的x坐标 (m)", "烟幕干扰弹起爆点的y坐标 (m)", "烟幕干扰弹起爆点的z坐标 (m)",
        "有效干扰时长 (s)"
    ]

    # 打印表头，每个字段占15个字符宽度
    header_line = ""
    for header in headers:
        header_line += f"{header:<15} "
    print(header_line)
    print("-" * 150)

    # 打印数据行
    for i, ((t_drop, t_fuse), individual_time) in enumerate(zip(smoke_params, individual_times)):
        p_drop = get_pos_drone(t_drop)
        p_detonation = p_drop + v_fy1_vector * t_fuse - np.array([0, 0, 0.5 * G * (t_fuse**2)])

        # 构建数据行
        data_line = ""
        if i == 0:
            # 第一行显示无人机信息
            data_line += f"{flight_angle_deg:<15.2f} "
            data_line += f"{flight_speed:<15.2f} "
        else:
            # 其他行无人机信息留空
            data_line += f"{'':15} {'':15} "

        # 烟幕弹编号
        data_line += f"{i+1:<15d} "

        # 投放点坐标
        data_line += f"{p_drop[0]:<15.2f} "
        data_line += f"{p_drop[1]:<15.2f} "
        data_line += f"{p_drop[2]:<15.2f} "

        # 起爆点坐标
        data_line += f"{p_detonation[0]:<15.2f} "
        data_line += f"{p_detonation[1]:<15.2f} "
        data_line += f"{p_detonation[2]:<15.2f} "

        # 有效干扰时长
        data_line += f"{individual_time:<15.4f}"

        print(data_line)

    print("\n" + "="*150)
    print(f"总有效遮蔽时间: {best_fitness:.4f}s")
    print("="*150)

    # 额外输出详细信息表格
    print("\n详细参数信息:")
    print("="*100)
    print(f"{'烟幕弹编号':<10} {'投放时间(s)':<12} {'引信时间(s)':<12} {'起爆时间(s)':<12} {'烟幕结束时间(s)':<15}")
    print("-" * 100)

    for i, (t_drop, t_fuse) in enumerate(smoke_params):
        t_detonation = t_drop + t_fuse
        t_smoke_end = t_detonation + T_SMOKE_DURATION
        print(f"{i+1:<10d} {t_drop:<12.3f} {t_fuse:<12.3f} {t_detonation:<12.3f} {t_smoke_end:<15.3f}")

    print("="*100)

def calculate_single_bomb_shielding_time_q2_version(strategy):
    """Q2版本的计算函数（完全复制）"""
    flight_angle_deg, flight_speed, t_drop, t_fuse = strategy
    flight_angle_rad = np.deg2rad(flight_angle_deg)
    dir_fy1 = np.array([np.cos(flight_angle_rad), np.sin(flight_angle_rad), 0])
    v_fy1_vector = dir_fy1 * flight_speed
    dir_m1 = (P_FAKE_TARGET - P_M1_START) / np.linalg.norm(P_FAKE_TARGET - P_M1_START)
    v_m1_vector = dir_m1 * V_M1_SPEED
    def get_pos_missile(t): return P_M1_START + v_m1_vector * t
    def get_pos_drone(t): return P_FY1_START + v_fy1_vector * t
    p_drop = get_pos_drone(t_drop)
    p_detonation = p_drop + v_fy1_vector * t_fuse - np.array([0, 0, 0.5 * G * (t_fuse**2)])
    t_detonation_start = t_drop + t_fuse
    t_smoke_end = t_detonation_start + T_SMOKE_DURATION
    dt = 0.01
    total_effective_time = 0.0
    t_impact = np.linalg.norm(P_FAKE_TARGET - P_M1_START) / V_M1_SPEED
    t_sim_end = min(t_smoke_end, t_impact)
    if t_detonation_start >= t_sim_end: return 0.0
    for t in np.arange(t_detonation_start, t_sim_end, dt):
        p_missile_now = get_pos_missile(t)
        time_since_detonation = t - t_detonation_start
        p_smoke_center_now = p_detonation - np.array([0, 0, V_SINK_SPEED * time_since_detonation])
        A, B, P = p_missile_now, P_TRUE_TARGET_CENTER, p_smoke_center_now
        AB, AP = B - A, P - A
        len_sq_AB = np.dot(AB, AB)
        if len_sq_AB < 1e-9: continue
        t_proj = np.dot(AP, AB) / len_sq_AB
        if t_proj < 0: dist_sq = np.dot(AP, AP)
        elif t_proj > 1: dist_sq = np.dot(P - B, P - B)
        else: dist_sq = np.dot(AP, AP) - (t_proj**2) * len_sq_AB
        if dist_sq <= R_SMOKE**2:
            total_effective_time += dt
    return total_effective_time

def calculate_single_bomb_shielding_time(strategy):
    """计算单个烟幕弹的遮蔽时间（与Q2逻辑完全一致）"""
    flight_angle_deg, flight_speed, t_drop, t_fuse = strategy

    # 计算飞行方向和导弹运动
    flight_angle_rad = np.deg2rad(flight_angle_deg)
    dir_fy1 = np.array([np.cos(flight_angle_rad), np.sin(flight_angle_rad), 0])
    v_fy1_vector = dir_fy1 * flight_speed
    dir_m1 = (P_FAKE_TARGET - P_M1_START) / np.linalg.norm(P_FAKE_TARGET - P_M1_START)
    v_m1_vector = dir_m1 * V_M1_SPEED

    def get_pos_missile(t):
        return P_M1_START + v_m1_vector * t

    def get_pos_drone(t):
        return P_FY1_START + v_fy1_vector * t

    # 计算烟幕弹轨迹
    p_drop = get_pos_drone(t_drop)
    p_detonation = p_drop + v_fy1_vector * t_fuse - np.array([0, 0, 0.5 * G * (t_fuse**2)])
    t_detonation_start = t_drop + t_fuse
    t_smoke_end = t_detonation_start + T_SMOKE_DURATION

    # 计算导弹撞击时间
    t_impact = np.linalg.norm(P_FAKE_TARGET - P_M1_START) / V_M1_SPEED
    t_sim_end = min(t_smoke_end, t_impact)

    if t_detonation_start >= t_sim_end:
        return 0.0

    # 使用与Q2完全相同的循环逻辑
    dt = 0.01
    total_effective_time = 0.0

    for t in np.arange(t_detonation_start, t_sim_end, dt):
        p_missile_now = get_pos_missile(t)
        time_since_detonation = t - t_detonation_start
        p_smoke_center_now = p_detonation - np.array([0, 0, V_SINK_SPEED * time_since_detonation])

        # 计算导弹到目标质心的连线与烟幕球的最短距离
        A, B, P = p_missile_now, P_TRUE_TARGET_CENTER, p_smoke_center_now
        AB, AP = B - A, P - A
        len_sq_AB = np.dot(AB, AB)

        if len_sq_AB < 1e-9:
            continue

        t_proj = np.dot(AP, AB) / len_sq_AB
        if t_proj < 0:
            dist_sq = np.dot(AP, AP)
        elif t_proj > 1:
            dist_sq = np.dot(P - B, P - B)
        else:
            dist_sq = np.dot(AP, AP) - (t_proj**2) * len_sq_AB

        if dist_sq <= R_SMOKE**2:
            total_effective_time += dt

    return total_effective_time

# --- 5. 调试和测试函数 ---
def calculate_theoretical_optimal_strategy():
    """计算理论最优的3枚烟幕弹策略"""
    print("=== 理论最优策略分析 ===")

    # Q2最优参数
    q2_optimal = [177.71, 80.34, 0.16, 2.68]
    q2_single_time = 4.72  # Q2的最优结果

    print(f"Q2单枚最优: {q2_single_time:.4f}s")
    print()

    # 策略A：时间完全重叠（3枚烟幕弹同时作用）
    strategy_a = [177.71, 80.34, 0.16, 2.68, 1.16, 2.68, 2.16, 2.68]
    print(f"策略A (时间重叠): {strategy_a}")
    print("理论效果: 约等于单枚效果，但遮蔽更稳定")

    # 策略B：连续遮蔽链
    strategy_b = [177.71, 80.34, 0.16, 2.68, 1.16, 19.0, 2.16, 37.5]  # 调整引信时间形成连续链
    print(f"策略B (连续遮蔽): {strategy_b}")
    print("理论效果: 可能超过单枚效果，形成更长遮蔽时间")

    # 策略C：基于几何优化的分布式投放
    strategy_c = [177.71, 80.34, 0.16, 2.68, 1.5, 2.0, 2.5, 1.5]  # 不同引信时间
    print(f"策略C (分布式): {strategy_c}")
    print("理论效果: 在不同时间点提供遮蔽，可能延长总时间")

    print("=== 理论分析结束 ===\n")

def debug_test_strategy():
    """测试一个简单策略来验证逻辑正确性"""
    print("=== 调试测试 ===")

    # 首先测试Q2的最优参数在不同版本函数上的表现
    q2_optimal = [177.71, 80.34, 0.16, 2.68]
    q2_result_original = calculate_single_bomb_shielding_time_q2_version(q2_optimal)
    q2_result_q3 = calculate_single_bomb_shielding_time(q2_optimal)

    print(f"Q2最优参数 {q2_optimal}")
    print(f"Q2原版函数结果: {q2_result_original:.4f}s")
    print(f"Q3版本函数结果: {q2_result_q3:.4f}s")
    print(f"Q2原始结果: 4.7200s")
    print(f"Q2原版差异: {q2_result_original - 4.7200:.4f}s")
    print(f"Q3版本差异: {q2_result_q3 - 4.7200:.4f}s")
    print()

    # 使用Q2最优解作为基础，测试不同的3枚烟幕弹策略
    q2_base = [177.71, 80.34]  # Q2最优角度和速度
    test_strategies = [
        # 策略1：基于Q2最优解，3枚烟幕弹时间重叠（理论上应该≈4.72s）
        q2_base + [0.16, 2.68, 1.16, 2.68, 2.16, 2.68],
        # 策略2：基于Q2最优解，3枚烟幕弹错开投放，形成连续遮蔽
        q2_base + [0.16, 2.68, 3.0, 2.68, 6.0, 2.68],
        # 策略3：基于Q2最优解，更紧密的时间安排
        q2_base + [0.16, 2.68, 1.16, 2.5, 2.16, 2.3],
        # 策略4：尝试延长总遮蔽时间的策略
        q2_base + [0.16, 2.68, 22.0, 2.68, 44.0, 2.68]
    ]

    for idx, test_strategy in enumerate(test_strategies, 1):
        print(f"=== 测试策略{idx}: {test_strategy} ===")

        # 计算总遮蔽时间
        total_time = calculate_total_shielding_time(test_strategy)
        print(f"总遮蔽时间: {total_time:.4f}s")

        # 计算每个烟雾弹的单独时间，并显示详细信息
        individual_times = []
        smoke_params = [(test_strategy[2], test_strategy[3]),
                       (test_strategy[4], test_strategy[5]),
                       (test_strategy[6], test_strategy[7])]

        for i, (t_drop, t_fuse) in enumerate(smoke_params):
            t_detonation = t_drop + t_fuse
            t_smoke_end = t_detonation + 20.0  # T_SMOKE_DURATION

            single_time = calculate_single_bomb_shielding_time([test_strategy[0], test_strategy[1], t_drop, t_fuse])
            individual_times.append(single_time)
            print(f"  烟雾弹{i+1}: 投放{t_drop:.1f}s, 起爆{t_detonation:.1f}s, 单独遮蔽{single_time:.4f}s")

        print(f"  单独时间之和: {sum(individual_times):.4f}s")
        print(f"  总时间与单独时间差: {total_time - sum(individual_times):.4f}s")
        print()

    # 导弹撞击时间
    t_impact = 67.0  # 已计算过
    print(f"导弹撞击时间: {t_impact:.1f}s")
    print("=== 调试测试结束 ===\n")

# --- 6. 主程序 ---
if __name__ == "__main__":
    print("="*60)
    print("问题三：FY1投放3枚烟幕干扰弹对M1实施干扰")
    print("="*60)

    # 先运行理论分析
    calculate_theoretical_optimal_strategy()

    # 再运行调试测试
    debug_test_strategy()

    # 创建GA实例并优化（调整参数以便快速测试）
    ga = GeneticAlgorithm(pop_size=150, generations=300, mutation_rate=0.15, crossover_rate=0.8)

    start_time = time.time()
    best_strategy, best_fitness, best_history, avg_history = ga.optimize()
    end_time = time.time()

    print(f"\n优化完成，耗时: {end_time - start_time:.2f}s")
    print("\n最优策略:")
    print(f"  飞行角度: {best_strategy[0]:.2f}°")

    # 验证角度合理性
    flight_angle_rad = np.deg2rad(best_strategy[0])
    dir_vector = np.array([np.cos(flight_angle_rad), np.sin(flight_angle_rad), 0])
    print(f"  飞行方向向量: ({dir_vector[0]:.3f}, {dir_vector[1]:.3f}, {dir_vector[2]:.3f})")

    # 计算朝向假目标的理论角度
    ideal_direction = (P_FAKE_TARGET - P_FY1_START)[:2]  # 只考虑xy平面
    ideal_angle = np.rad2deg(np.arctan2(ideal_direction[1], ideal_direction[0]))
    if ideal_angle < 0:
        ideal_angle += 360
    print(f"  理论朝向假目标角度: {ideal_angle:.2f}°")
    print(f"  角度偏差: {abs(best_strategy[0] - ideal_angle):.2f}°")

    print(f"  飞行速度: {best_strategy[1]:.2f} m/s")
    print(f"  第1枚弹投放时间: {best_strategy[2]:.3f}s, 引信时间: {best_strategy[3]:.3f}s")
    print(f"  第2枚弹投放时间: {best_strategy[4]:.3f}s, 引信时间: {best_strategy[5]:.3f}s")
    print(f"  第3枚弹投放时间: {best_strategy[6]:.3f}s, 引信时间: {best_strategy[7]:.3f}s")
    print(f"  总有效遮蔽时间: {best_fitness:.4f}s")

    # 按照result1.xlsx格式输出结果
    print_results_in_excel_format(best_strategy, best_fitness)

    print("\n问题三求解完成！")
