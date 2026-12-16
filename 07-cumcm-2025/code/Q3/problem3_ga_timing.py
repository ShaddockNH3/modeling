# problem3_ga_timing.py
# 问题三：采用“相对时序编码”的遗传算法

import numpy as np
import random
import time
# import pandas as pd # 这段代码里 pandas 未被使用，可以注释掉

# --- 1. 初始化战场参数 (不变) ---
G = 9.8
P_M1_START = np.array([20000.0, 0.0, 2000.0])
V_M1_SPEED = 300.0
P_FY1_START = np.array([17800.0, 0.0, 1800.0])
P_FAKE_TARGET = np.array([0.0, 0.0, 0.0])
R_SMOKE = 10.0
V_SINK_SPEED = 3.0
T_SMOKE_DURATION = 20.0
P_TRUE_TARGET_CENTER = np.array([0.0, 200.0, 5.0]) # 采用质心模型

# --- 2. 评估函数 (不变) ---
# (calculate_total_shielding_time 函数与您提供的版本完全相同, 此处省略以保持简洁)
# (您只需将您版本中的函数完整复制到这里即可)
def calculate_total_shielding_time(strategy):
    flight_angle_deg, flight_speed, t_drop1, t_fuse1, t_drop2, t_fuse2, t_drop3, t_fuse3 = strategy
    if not (70 <= flight_speed <= 140): return 0.0
    if not (t_drop2 >= t_drop1 + 1.0): return 0.0
    if not (t_drop3 >= t_drop2 + 1.0): return 0.0
    if any(t < 0 for t in [t_drop1, t_fuse1, t_drop2, t_fuse2, t_drop3, t_fuse3]): return 0.0
    flight_angle_rad = np.deg2rad(flight_angle_deg)
    dir_fy1 = np.array([np.cos(flight_angle_rad), np.sin(flight_angle_rad), 0])
    v_fy1_vector = dir_fy1 * flight_speed
    dir_m1 = (P_FAKE_TARGET - P_M1_START) / np.linalg.norm(P_FAKE_TARGET - P_M1_START)
    v_m1_vector = dir_m1 * V_M1_SPEED
    t_impact = np.linalg.norm(P_FAKE_TARGET - P_M1_START) / V_M1_SPEED
    smoke_bombs = [(t_drop1, t_fuse1), (t_drop2, t_fuse2), (t_drop3, t_fuse3)]
    bomb_params = []
    for t_drop, t_fuse in smoke_bombs:
        p_drop = P_FY1_START + v_fy1_vector * t_drop
        p_detonation = p_drop + v_fy1_vector * t_fuse - np.array([0, 0, 0.5 * G * (t_fuse**2)])
        t_detonation_start = t_drop + t_fuse
        t_smoke_end = t_detonation_start + T_SMOKE_DURATION
        if t_detonation_start < t_impact:
            bomb_params.append((p_detonation, t_detonation_start, min(t_smoke_end, t_impact)))
    if not bomb_params: return 0.0
    all_start_times = [params[1] for params in bomb_params]
    all_end_times = [params[2] for params in bomb_params]
    t_sim_start = min(all_start_times)
    t_sim_end = max(all_end_times)
    dt = 0.01
    t_array = np.arange(t_sim_start, t_sim_end, dt)
    n_times = len(t_array)
    if n_times == 0: return 0.0
    p_missile_array = P_M1_START[np.newaxis, :] + v_m1_vector[np.newaxis, :] * t_array[:, np.newaxis]
    is_shielded_array = np.zeros(n_times, dtype=bool)
    for p_detonation, t_detonation_start, t_smoke_end in bomb_params:
        valid_mask = (t_array >= t_detonation_start) & (t_array < t_smoke_end)
        if not np.any(valid_mask): continue
        time_since_detonation = t_array[valid_mask] - t_detonation_start
        p_smoke_centers = p_detonation[np.newaxis, :] - np.array([0, 0, V_SINK_SPEED])[np.newaxis, :] * time_since_detonation[:, np.newaxis]
        p_missile_valid = p_missile_array[valid_mask]
        AB = P_TRUE_TARGET_CENTER[np.newaxis, :] - p_missile_valid
        AP = p_smoke_centers - p_missile_valid
        len_sq_AB = np.sum(AB**2, axis=1)
        valid_distance_mask = len_sq_AB >= 1e-9
        if not np.any(valid_distance_mask): continue
        t_proj = np.zeros(len(AB))
        t_proj[valid_distance_mask] = np.sum(AP[valid_distance_mask] * AB[valid_distance_mask], axis=1) / len_sq_AB[valid_distance_mask]
        dist_sq = np.zeros(len(AB))
        mask_before = valid_distance_mask & (t_proj < 0)
        if np.any(mask_before): dist_sq[mask_before] = np.sum(AP[mask_before]**2, axis=1)
        mask_after = valid_distance_mask & (t_proj > 1)
        if np.any(mask_after):
            PB = P_TRUE_TARGET_CENTER[np.newaxis, :] - p_smoke_centers[mask_after]
            dist_sq[mask_after] = np.sum(PB**2, axis=1)
        mask_between = valid_distance_mask & (t_proj >= 0) & (t_proj <= 1)
        if np.any(mask_between):
            dist_sq[mask_between] = (np.sum(AP[mask_between]**2, axis=1) - t_proj[mask_between]**2 * len_sq_AB[mask_between])
        bomb_shielded = dist_sq <= R_SMOKE**2
        is_shielded_array[valid_mask] |= bomb_shielded
    total_effective_time = np.sum(is_shielded_array) * dt
    return total_effective_time


# --- 3. 遗传算法实现 (采用相对时序编码) ---
class GeneticAlgorithm:
    def __init__(self, pop_size=150, generations=300, mutation_rate=0.15, crossover_rate=0.8):
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        
        # ✨【核心改造】重新定义变量边界
        # 变量: [flight_angle, flight_speed, t_drop1, t_fuse1, Δt_drop2, t_fuse2, Δt_drop3, t_fuse3]
        self.bounds = [
            (170, 190),      # flight_angle_deg (聚焦Q2最优角度附近)
            (70, 140),        # flight_speed (聚焦Q2最优速度附近)
            (0.1, 5),        # t_drop1 (第1枚早期投放)
            (2.0, 4.0),      # t_fuse1 (基于Q2最优引信时间)
            (1.0, 5.0),      # Δt_drop2 (距上一次投放的间隔, 最小为1s)
            (2.0, 5.0),      # t_fuse2 (引信时间)
            (1.0, 5.0),      # Δt_drop3 (距上一次投放的间隔, 最小为1s)
            (2.0, 5.0)       # t_fuse3 (引信时间)
        ]
    
    def create_individual(self):
        # ✨【核心改造】创建个体时不再需要修复步骤
        individual = [random.uniform(low, high) for low, high in self.bounds]
        return individual
    
    def create_population(self):
        return [self.create_individual() for _ in range(self.pop_size)]
    
    def evaluate_fitness(self, individual):
        # ✨【核心改造】在评估前, 将“相对时序”解码为“绝对时序”
        decoded_strategy = individual.copy()
        t_drop1 = decoded_strategy[2]
        delta_t_drop2 = decoded_strategy[4]
        delta_t_drop3 = decoded_strategy[6]
        
        t_drop2 = t_drop1 + delta_t_drop2
        t_drop3 = t_drop2 + delta_t_drop3
        
        decoded_strategy[4] = t_drop2
        decoded_strategy[6] = t_drop3
        
        try:
            # 传入解码后的绝对时间策略进行评估
            return calculate_total_shielding_time(decoded_strategy)
        except:
            return 0.0
    
    def tournament_selection(self, population, fitness_scores, tournament_size=3):
        selected = []
        for _ in range(len(population)):
            tournament_indices = random.sample(range(len(population)), tournament_size)
            tournament_fitness = [fitness_scores[i] for i in tournament_indices]
            winner_index = tournament_indices[np.argmax(tournament_fitness)]
            selected.append(population[winner_index].copy())
        return selected
    
    def crossover(self, parent1, parent2):
        if random.random() > self.crossover_rate:
            return parent1.copy(), parent2.copy()
        
        child1, child2 = parent1.copy(), parent2.copy()
        crossover_point = random.randint(1, len(parent1) - 1)
        child1[crossover_point:], child2[crossover_point:] = parent2[crossover_point:], parent1[crossover_point:]
        
        # ✨【核心改造】交叉后不再需要修复步骤
        return child1, child2
    
    def mutate(self, individual):
        mutated = individual.copy()
        for i in range(len(mutated)):
            if random.random() < self.mutation_rate:
                low, high = self.bounds[i]
                mutated[i] = random.uniform(low, high)
        
        # ✨【核心改造】变异后不再需要修复步骤
        return mutated
    
    def optimize(self):
        print("开始遗传算法优化 (相对时序编码版)...")
        print(f"种群大小: {self.pop_size}, 迭代代数: {self.generations}")
        
        population = self.create_population()
        best_fitness_history = []
        
        for generation in range(self.generations):
            fitness_scores = [self.evaluate_fitness(ind) for ind in population]
            
            best_fitness = np.max(fitness_scores)
            avg_fitness = np.mean(fitness_scores)
            best_fitness_history.append(best_fitness)
            
            if (generation + 1) % 20 == 0 or generation == self.generations - 1:
                print(f"第 {generation+1} 代: 最佳适应度 = {best_fitness:.4f}, 平均适应度 = {avg_fitness:.4f}")
            
            selected_population = self.tournament_selection(population, fitness_scores)
            
            new_population = []
            # 保留上一代最优个体 (精英主义)
            elite_index = np.argmax(fitness_scores)
            new_population.append(population[elite_index].copy())
            
            while len(new_population) < self.pop_size:
                p1_idx, p2_idx = random.sample(range(len(selected_population)), 2)
                parent1, parent2 = selected_population[p1_idx], selected_population[p2_idx]
                
                child1, child2 = self.crossover(parent1, parent2)
                child1 = self.mutate(child1)
                child2 = self.mutate(child2)
                
                new_population.extend([child1, child2])
            
            population = new_population[:self.pop_size]
        
        final_fitness_scores = [self.evaluate_fitness(ind) for ind in population]
        best_index = np.argmax(final_fitness_scores)
        best_individual = population[best_index]
        best_fitness = final_fitness_scores[best_index]
        
        return best_individual, best_fitness

# --- 4. 主程序 ---
if __name__ == "__main__":
    start_time = time.time()
    
    ga = GeneticAlgorithm(pop_size=150, generations=300)
    best_strategy_encoded, best_fitness = ga.optimize()
    
    end_time = time.time()
    
    print(f"\n优化完成，耗时: {end_time - start_time:.2f}s")
    print(f"\n最优总有效遮蔽时间: {best_fitness:.4f}s")

    # ✨【核心改造】解码最终结果用于展示
    final_strategy_decoded = best_strategy_encoded.copy()
    final_strategy_decoded[4] = best_strategy_encoded[2] + best_strategy_encoded[4]
    final_strategy_decoded[6] = final_strategy_decoded[4] + best_strategy_encoded[6]

    print("\n最优策略 (解码后):")
    print(f"  - 飞行角度: {final_strategy_decoded[0]:.2f}°")
    print(f"  - 飞行速度: {final_strategy_decoded[1]:.2f} m/s")
    print(f"  - 第1枚弹投放: {final_strategy_decoded[2]:.3f}s, 引信: {final_strategy_decoded[3]:.3f}s")
    print(f"  - 第2枚弹投放: {final_strategy_decoded[4]:.3f}s, 引信: {final_strategy_decoded[5]:.3f}s")
    print(f"  - 第3枚弹投放: {final_strategy_decoded[6]:.3f}s, 引信: {final_strategy_decoded[7]:.3f}s")

    print("\n问题三 (相对时序编码GA) 求解完成！")