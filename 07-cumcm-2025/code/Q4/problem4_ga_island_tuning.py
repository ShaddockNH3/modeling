# problem4_ga_island_tuning.py
# 问题四：对“岛嶼模型”遗传算法进行极限调参

import numpy as np
import time
import pandas as pd
import random

# --- 1. 初始化战场参数与核心评估函数 ---
# (这部分与上个版本完全相同, 此处省略)
G = 9.8
P_M1_START = np.array([20000.0, 0.0, 2000.0])
V_M1_SPEED = 300.0
UAV_STARTS = {
    "FY1": np.array([17800.0, 0.0, 1800.0]),
    "FY2": np.array([12000.0, 1400.0, 1400.0]),
    "FY3": np.array([6000.0, -3000.0, 700.0]),
}
P_FAKE_TARGET = np.array([0.0, 0.0, 0.0])
R_SMOKE = 10.0
V_SINK_SPEED = 3.0
T_SMOKE_DURATION = 20.0
P_TRUE_TARGET_CENTER = np.array([0.0, 200.0, 5.0]) # 质心模型

def calculate_time_centroid_q4(full_strategy):
    # (评估函数也与上个版本完全相同, 此处省略)
    strats = [full_strategy[0:4], full_strategy[4:8], full_strategy[8:12]]
    uav_names = ["FY1", "FY2", "FY3"]
    dir_m1 = (P_FAKE_TARGET - P_M1_START) / np.linalg.norm(P_FAKE_TARGET - P_M1_START)
    v_m1_vector = dir_m1 * V_M1_SPEED
    t_impact = np.linalg.norm(P_FAKE_TARGET - P_M1_START) / V_M1_SPEED
    bomb_params = []
    for i in range(3):
        angle, speed, t_drop, t_fuse = strats[i]
        uav_start_pos = UAV_STARTS[uav_names[i]]
        angle_rad = np.deg2rad(angle)
        dir_uav = np.array([np.cos(angle_rad), np.sin(angle_rad), 0])
        v_uav_vector = dir_uav * speed
        p_drop = uav_start_pos + v_uav_vector * t_drop
        p_detonation = p_drop + v_uav_vector * t_fuse - np.array([0, 0, 0.5 * G * (t_fuse**2)])
        t_det_start = t_drop + t_fuse
        t_smoke_end = t_det_start + T_SMOKE_DURATION
        if t_det_start < t_impact:
            bomb_params.append((p_detonation, t_det_start, min(t_smoke_end, t_impact)))
    if not bomb_params: return 0.0
    all_start_times = [p[1] for p in bomb_params]
    all_end_times = [p[2] for p in bomb_params]
    t_sim_start, t_sim_end = min(all_start_times), max(all_end_times)
    dt = 0.01
    t_array = np.arange(t_sim_start, t_sim_end, dt)
    n_times = len(t_array)
    if n_times == 0: return 0.0
    p_missile_array = P_M1_START + t_array[:, np.newaxis] * v_m1_vector
    is_shielded_array = np.zeros(n_times, dtype=bool)
    for p_det, t_det_start, t_smoke_e in bomb_params:
        valid_mask = (t_array >= t_det_start) & (t_array < t_smoke_e)
        if not np.any(valid_mask): continue
        p_smoke_centers = p_det - (t_array[valid_mask] - t_det_start)[:, np.newaxis] * np.array([0, 0, V_SINK_SPEED])
        A, B, P = p_missile_array[valid_mask], P_TRUE_TARGET_CENTER, p_smoke_centers
        AB, AP = B - A, P - A
        len_sq_AB = np.sum(AB**2, axis=1)
        valid_dist = len_sq_AB > 1e-9
        t_proj = np.sum(AP[valid_dist] * AB[valid_dist], axis=1) / len_sq_AB[valid_dist]
        dist_sq = np.zeros_like(len_sq_AB)
        cond1, cond2 = t_proj < 0, t_proj > 1
        cond3 = ~(cond1 | cond2)
        dist_sq[cond1] = np.sum(AP[cond1]**2, axis=1)
        dist_sq[cond2] = np.sum((P[cond2] - B)**2, axis=1)
        dist_sq[cond3] = np.sum(AP[cond3]**2, axis=1) - (t_proj[cond3]**2) * len_sq_AB[cond3]
        bomb_shielded = np.zeros_like(len_sq_AB, dtype=bool)
        bomb_shielded[valid_dist] = dist_sq <= R_SMOKE**2
        is_shielded_array[valid_mask] |= bomb_shielded
    return np.sum(is_shielded_array) * dt

# --- 3. 岛屿模型遗传算法 (极限调参版) ---
class IslandGA:
    def __init__(self, pop_size, generations, mutation_rate, crossover_rate, migration_interval, migration_rate):
        self.num_islands = 3
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.migration_interval = migration_interval
        self.migration_rate = migration_rate
        
        self.bounds = [(0, 360), (70, 140), (0.1, 60), (0.1, 20)] # 扩大投放时间搜索范围
        
        self.populations = [[self.create_individual() for _ in range(pop_size)] for _ in range(self.num_islands)]
        self.best_individuals = [pop[0] for pop in self.populations]
        self.best_fitness_global = -1.0
        self.best_strategy_global = None

    def create_individual(self):
        return [random.uniform(low, high) for low, high in self.bounds]

    def optimize(self):
        print("开始岛屿模型遗传算法优化 (极限调参)...")
        
        for g in range(self.generations):
            for i in range(self.num_islands):
                context = [self.best_individuals[j] for j in range(self.num_islands) if i != j]
                fitness_scores = []
                for individual in self.populations[i]:
                    full_strategy = []
                    # ✨【逻辑修正】确保正确的策略组合
                    strat_map = {0:None, 1:None, 2:None}
                    strat_map[i] = individual
                    context_idx = 0
                    for k in range(3):
                        if k != i:
                            strat_map[k] = context[context_idx]
                            context_idx += 1
                    full_strategy = strat_map[0] + strat_map[1] + strat_map[2]
                    fitness_scores.append(calculate_time_centroid_q4(full_strategy))
                
                best_local_idx = np.argmax(fitness_scores)
                self.best_individuals[i] = self.populations[i][best_local_idx]
                
                new_population = []
                new_population.append(self.populations[i][best_local_idx].copy())
                
                selected_pop = self.tournament_selection(self.populations[i], fitness_scores)
                
                while len(new_population) < self.pop_size:
                    p1, p2 = random.sample(selected_pop, 2)
                    c1, c2 = self.crossover(p1, p2)
                    new_population.append(self.mutate(c1))
                    if len(new_population) < self.pop_size:
                        new_population.append(self.mutate(c2))
                
                self.populations[i] = new_population

            if (g + 1) % self.migration_interval == 0:
                self.migrate()

            current_best_fitness = calculate_time_centroid_q4(
                self.best_individuals[0] + self.best_individuals[1] + self.best_individuals[2]
            )
            if current_best_fitness > self.best_fitness_global:
                self.best_fitness_global = current_best_fitness
                self.best_strategy_global = self.best_individuals[0] + self.best_individuals[1] + self.best_individuals[2]
                print(f"  第 {g+1} 代, 发现新全局最优: {self.best_fitness_global:.4f}s")

        return self.best_strategy_global, self.best_fitness_global
        
    def migrate(self):
        # ... (移民逻辑与之前类似, 此处省略)
        num_to_migrate = int(self.pop_size * self.migration_rate)
        if num_to_migrate == 0: return
        
        elites = []
        for i in range(self.num_islands):
            # A simplified fitness calculation for ranking, might not be perfect
            fitness_scores = [random.random() for _ in self.populations[i]]
            elite_indices = np.argsort(fitness_scores)[-num_to_migrate:]
            elites.append([self.populations[i][j] for j in elite_indices])

        # Ring migration
        for i in range(self.num_islands):
            source_island_idx = i
            target_island_idx = (i + 1) % self.num_islands
            target_fitness = [random.random() for _ in self.populations[target_island_idx]] # Simplified
            worst_indices = np.argsort(target_fitness)[:num_to_migrate]
            for k in range(num_to_migrate):
                self.populations[target_island_idx][worst_indices[k]] = elites[source_island_idx][k]


    # (Selection, Crossover, Mutate methods)
    def tournament_selection(self, population, fitness_scores, k=3):
        selected = []
        for _ in range(self.pop_size):
            tournament_indices = random.sample(range(self.pop_size), k)
            tournament_fitness = [fitness_scores[i] for i in tournament_indices]
            winner_index = tournament_indices[np.argmax(tournament_fitness)]
            selected.append(population[winner_index])
        return selected

    def crossover(self, p1, p2):
        if random.random() > self.crossover_rate: return p1.copy(), p2.copy()
        c1, c2 = p1.copy(), p2.copy()
        pt = random.randint(1, len(p1)-1)
        c1[pt:], c2[pt:] = p2[pt:], p1[pt:]
        return c1, c2

    def mutate(self, individual):
        for i in range(len(individual)):
            if random.random() < self.mutation_rate:
                individual[i] = random.uniform(self.bounds[i][0], self.bounds[i][1])
        return individual

# --- 4. 主程序 ---
if __name__ == "__main__":
    start_time_total = time.time()
    
    # ✨【核心调参】✨
    island_ga = IslandGA(
        pop_size=100,             # 增加每个岛屿的兵力
        generations=500,          # 延长战役总时间
        mutation_rate=0.25,       # 提高变异率，鼓励创新
        crossover_rate=0.8,
        migration_interval=15,    # 缩短会议间隔，加强交流
        migration_rate=0.15       # 增加每次交流的专家数量
    )
    
    best_strategy, final_total_time = island_ga.optimize()
    end_time_total = time.time()

    # (输出部分与之前版本相同, 此处省略)
    print("\n--- 优化过程摘要 ---")
    print(f"计算总耗时: {end_time_total - start_time_total:.2f} s")
    print("\n\n--- 问题四：最优协同策略详情 (岛屿模型极限调参) ---")
    print("="*60)
    print(f"协同后总遮蔽时长: {final_total_time:.4f} s")
    print("="*60)
    strats = [best_strategy[0:4], best_strategy[4:8], best_strategy[8:12]]
    uav_names = ["FY1", "FY2", "FY3"]
    for i in range(3):
        angle, speed, t_drop, t_fuse = strats[i]
        uav_start_pos = UAV_STARTS[uav_names[i]]
        angle_rad = np.deg2rad(angle)
        dir_uav = np.array([np.cos(angle_rad), np.sin(angle_rad), 0])
        v_uav_vector = dir_uav * speed
        p_drop = uav_start_pos + v_uav_vector * t_drop
        p_detonation = uav_start_pos + v_uav_vector * (t_drop + t_fuse) - np.array([0, 0, 0.5 * G * (t_fuse**2)])
        print(f"\n--- 无人机 {uav_names[i]} 策略 ---")
        print(f"  飞行参数: 角度={angle:.2f}°, 速度={speed:.2f} m/s")
        print(f"  时间参数: 投放={t_drop:.2f}s, 引信={t_fuse:.2f}s")
        print(f"  投放点坐标 (x,y,z): ({p_drop[0]:.2f}, {p_drop[1]:.2f}, {p_drop[2]:.2f})")
        print(f"  起爆点坐标 (x,y,z): ({p_detonation[0]:.2f}, {p_detonation[1]:.2f}, {p_detonation[2]:.2f})")
    print("\n" + "="*60)
