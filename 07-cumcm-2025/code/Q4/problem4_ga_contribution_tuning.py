# problem4_ga_contribution_tuning.py
# 问题四：对“基于贡献度评估的协同进化算法”进行极限调参

import numpy as np
import time
import pandas as pd
import random

# --- 1. 初始化战场参数 ---
G = 9.8
P_M1_START = np.array([20000.0, 0.0, 2000.0])
V_M1_SPEED = 300.0
UAV_INFO = {
    0: {"name": "FY1", "start_pos": np.array([17800.0, 0.0, 1800.0])},
    1: {"name": "FY2", "start_pos": np.array([12000.0, 1400.0, 1400.0])},
    2: {"name": "FY3", "start_pos": np.array([6000.0, -3000.0, 700.0])},
}
P_FAKE_TARGET = np.array([0.0, 0.0, 0.0])
R_SMOKE = 10.0
V_SINK_SPEED = 3.0
T_SMOKE_DURATION = 20.0
P_TRUE_TARGET_CENTER = np.array([0.0, 200.0, 5.0]) # 质心模型

# --- 2. 核心评估函数 (与修正版相同) ---
def calculate_time_centroid_flexible(strategy_tuples):
    # (评估函数与上一个版本完全相同, 此处省略)
    if not strategy_tuples: return 0.0
    dir_m1 = (P_FAKE_TARGET - P_M1_START) / np.linalg.norm(P_FAKE_TARGET - P_M1_START)
    v_m1_vector = dir_m1 * V_M1_SPEED
    t_impact = np.linalg.norm(P_FAKE_TARGET - P_M1_START) / V_M1_SPEED
    bomb_params = []
    for uav_idx, strategy in strategy_tuples:
        angle, speed, t_drop, t_fuse = strategy
        uav_start_pos = UAV_INFO[uav_idx]["start_pos"]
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

# --- 3. 基于贡献度评估的协同进化算法 (极限调参版) ---
class ContributionGA:
    def __init__(self, pop_size, generations, migration_interval, migration_rate, mutation_rate):
        self.num_islands = 3
        self.pop_size = pop_size
        self.generations = generations
        self.migration_interval = migration_interval
        self.migration_rate = migration_rate
        self.mutation_rate = mutation_rate
        self.bounds = [(0, 360), (70, 140), (0.1, 60), (0.1, 20)]
        self.populations = [[self.create_individual() for _ in range(pop_size)] for _ in range(self.num_islands)]
        self.best_individuals = [pop[0] for pop in self.populations]
        self.best_fitness_global = -1.0
        self.best_strategy_global = None

    def create_individual(self):
        return [random.uniform(low, high) for low, high in self.bounds]

    def optimize(self):
        print("开始基于贡献度评估的协同进化算法 (极限调参)...")
        
        for g in range(self.generations):
            all_fitness_scores = []
            for i in range(self.num_islands):
                context_partners = [(j, self.best_individuals[j]) for j in range(self.num_islands) if i != j]
                baseline_score = calculate_time_centroid_flexible(context_partners)
                fitness_scores = [calculate_time_centroid_flexible(context_partners + [(i, ind)]) - baseline_score for ind in self.populations[i]]
                all_fitness_scores.append(fitness_scores)
                best_local_idx = np.argmax(fitness_scores)
                self.best_individuals[i] = self.populations[i][best_local_idx]

            for i in range(self.num_islands):
                self.populations[i] = self.evolve_island(self.populations[i], all_fitness_scores[i])

            if (g + 1) % self.migration_interval == 0 and g > 0:
                self.migrate(all_fitness_scores)

            current_team_strategy_tuple = [(idx, ind) for idx, ind in enumerate(self.best_individuals)]
            current_best_fitness = calculate_time_centroid_flexible(current_team_strategy_tuple)
            
            if current_best_fitness > self.best_fitness_global:
                self.best_fitness_global = current_best_fitness
                self.best_strategy_global = sum(self.best_individuals, [])
                print(f"  第 {g+1} 代, 发现新全局最优: {self.best_fitness_global:.4f}s")

        return self.best_strategy_global, self.best_fitness_global

    def evolve_island(self, population, fitness_scores):
        new_population = []
        elite_idx = np.argmax(fitness_scores)
        new_population.append(population[elite_idx].copy())
        
        while len(new_population) < self.pop_size:
            p1_idx = self.tournament_selection(fitness_scores)
            p2_idx = self.tournament_selection(fitness_scores)
            parent1, parent2 = population[p1_idx], population[p2_idx]
            c1, c2 = self.crossover(parent1, parent2)
            new_population.append(self.mutate(c1))
            if len(new_population) < self.pop_size:
                 new_population.append(self.mutate(c2))
        return new_population
        
    def tournament_selection(self, scores, k=3):
        selection_ix = random.randrange(len(scores))
        for ix in random.sample(range(len(scores)), k - 1):
            if scores[ix] > scores[selection_ix]:
                selection_ix = ix
        return selection_ix

    def migrate(self, all_fitness_scores):
        num_to_migrate = int(self.pop_size * self.migration_rate)
        if num_to_migrate == 0: return
        elites = []
        for i in range(self.num_islands):
            elite_indices = np.argsort(all_fitness_scores[i])[-num_to_migrate:]
            elites.append([self.populations[i][j] for j in elite_indices])
        for i in range(self.num_islands):
            target_island_idx = (i + 1) % self.num_islands
            worst_indices = np.argsort(all_fitness_scores[target_island_idx])[:num_to_migrate]
            for k in range(num_to_migrate):
                self.populations[target_island_idx][worst_indices[k]] = elites[i][k]

    def crossover(self, p1, p2, crossover_rate=0.9):
        if random.random() > crossover_rate: return p1.copy(), p2.copy()
        c1, c2 = p1.copy(), p2.copy()
        pt = random.randint(1, len(p1)-1)
        c1[pt:], c2[pt:] = p2[pt:], c1[pt:] # A small fix in crossover logic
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
    ga = ContributionGA(
        pop_size=100,             # 每个岛屿的特种兵数量
        generations=600,          # 极长的战役推演时间
        migration_interval=20,    # 更加频繁的战术会议
        migration_rate=0.2,       # 更深度的技术交流
        mutation_rate=0.25        # 鼓励战术创新
    )
    
    best_strategy, final_total_time = ga.optimize()
    end_time_total = time.time()
    
    # (输出部分与之前版本相同)
    print("\n--- 优化过程摘要 ---")
    print(f"计算总耗时: {end_time_total - start_time_total:.2f} s")
    print("\n\n--- 问题四：最优协同策略详情 (贡献度极限调参) ---")
    print("="*60)
    print(f"协同后总遮蔽时长: {final_total_time:.4f} s")
    print("="*60)
    strats = [best_strategy[0:4], best_strategy[4:8], best_strategy[8:12]]
    for i in range(3):
        angle, speed, t_drop, t_fuse = strats[i]
        uav_start_pos = UAV_INFO[i]["start_pos"]
        angle_rad = np.deg2rad(angle)
        dir_uav = np.array([np.cos(angle_rad), np.sin(angle_rad), 0])
        v_uav_vector = dir_uav * speed
        p_drop = uav_start_pos + v_uav_vector * t_drop
        p_detonation = uav_start_pos + v_uav_vector * (t_drop + t_fuse) - np.array([0, 0, 0.5 * G * (t_fuse**2)])
        print(f"\n--- 无人机 {UAV_INFO[i]['name']} 策略 ---")
        print(f"  飞行参数: 角度={angle:.2f}°, 速度={speed:.2f} m/s")
        print(f"  时间参数: 投放={t_drop:.2f}s, 引信={t_fuse:.2f}s")
        print(f"  投放点坐标 (x,y,z): ({p_drop[0]:.2f}, {p_drop[1]:.2f}, {p_drop[2]:.2f})")
        print(f"  起爆点坐标 (x,y,z): ({p_detonation[0]:.2f}, {p_detonation[1]:.2f}, {p_detonation[2]:.2f})")
    print("\n" + "="*60)
