# optimizers_cloud.py
# Q5专用优化器工具箱 - 云端版本
# 集成Q2-Q4的最强算法，支持快速云端运行

import numpy as np
import random
import time
from typing import Dict, List, Tuple, Optional

# --- 基础参数导入 ---
G = 9.8
MISSILE_INFO = {
    0: {"name": "M1", "start_pos": np.array([20000.0, 0.0, 2000.0])},
    1: {"name": "M2", "start_pos": np.array([19000.0, 600.0, 2100.0])},
    2: {"name": "M3", "start_pos": np.array([18000.0, -600.0, 1900.0])}
}
UAV_INFO = {
    0: {"name": "FY1", "start_pos": np.array([17800.0, 0.0, 1800.0])},
    1: {"name": "FY2", "start_pos": np.array([12000.0, 1400.0, 1400.0])},
    2: {"name": "FY3", "start_pos": np.array([6000.0, -3000.0, 700.0])},
    3: {"name": "FY4", "start_pos": np.array([11000.0, 2000.0, 1800.0])},
    4: {"name": "FY5", "start_pos": np.array([13000.0, -2000.0, 1300.0])}
}

V_MISSILE_SPEED = 300.0
P_FAKE_TARGET = np.array([0.0, 0.0, 0.0])
R_SMOKE = 10.0
V_SINK_SPEED = 3.0
T_SMOKE_DURATION = 20.0

# 质心模型参数（来自Q1）
R_CYLINDER = 7.0
H_CYLINDER = 10.0
P_CYLINDER_BASE_CENTER = np.array([0.0, 200.0, 0.0])
P_TRUE_TARGET_CENTER = P_CYLINDER_BASE_CENTER + np.array([0, 0, H_CYLINDER / 2])  # 质心位置

class OptimizationToolbox:
    """Q5专用优化器工具箱 - 云端快速版本"""
    
    def __init__(self):
        self.bounds = [(0, 360), (70, 140), (0.1, 60), (0.1, 20)]  # [角度, 速度, 投放时间, 引信时间]
        
    def solve_single_uav_single_missile(self, missile_id: int, uav_id: int, 
                                      method: str = "auto", pop_size: int = 60, 
                                      generations: int = 80) -> Tuple[List[float], float]:
        """
        单无人机单导弹优化（Q3核心算法）
        专为云端快速运行优化
        """
        print(f"    🔧 优化器工具箱启动: {method}方法")
        
        if method == "auto":
            # 自动选择最佳方法
            return self._fast_genetic_algorithm(missile_id, uav_id, pop_size, generations)
        elif method == "ga":
            return self._fast_genetic_algorithm(missile_id, uav_id, pop_size, generations)
        elif method == "hybrid":
            return self._hybrid_optimization(missile_id, uav_id, pop_size, generations)
        else:
            return self._fast_genetic_algorithm(missile_id, uav_id, pop_size, generations)
    
    def _fast_genetic_algorithm(self, missile_id: int, uav_id: int, pop_size: int, generations: int) -> Tuple[List[float], float]:
        """快速遗传算法（Q3优化版）"""
        
        # 初始化种群
        population = [self._create_individual() for _ in range(pop_size)]
        best_individual = None
        best_fitness = -1.0
        
        for gen in range(generations):
            # 评估种群
            fitness_scores = []
            for individual in population:
                fitness = self._evaluate_individual_centroid(missile_id, uav_id, individual)
                fitness_scores.append(fitness)
                
                if fitness > best_fitness:
                    best_fitness = fitness
                    best_individual = individual.copy()
            
            # 快速进化（简化版）
            if gen < generations - 1:
                population = self._evolve_population_fast(population, fitness_scores)
        
        return best_individual, best_fitness
    
    def _hybrid_optimization(self, missile_id: int, uav_id: int, pop_size: int, generations: int) -> Tuple[List[float], float]:
        """混合优化算法（GA + 局部搜索）"""
        
        # 第一阶段：快速GA找到好的起点
        ga_result, ga_fitness = self._fast_genetic_algorithm(missile_id, uav_id, pop_size//2, generations//2)
        
        # 第二阶段：局部搜索精细调优
        best_individual = ga_result.copy()
        best_fitness = ga_fitness
        
        # 局部搜索
        for _ in range(20):  # 20次局部搜索
            candidate = self._local_search_step(best_individual)
            fitness = self._evaluate_individual_centroid(missile_id, uav_id, candidate)
            if fitness > best_fitness:
                best_fitness = fitness
                best_individual = candidate.copy()
        
        return best_individual, best_fitness
    
    def _create_individual(self) -> List[float]:
        """创建个体"""
        return [random.uniform(low, high) for low, high in self.bounds]
    
    def _evaluate_individual_centroid(self, missile_id: int, uav_id: int, individual: List[float]) -> float:
        """基于质心模型的个体评估（来自Q1思路）"""
        angle, speed, t_drop, t_fuse = individual
        
        # 计算无人机轨迹
        uav_start_pos = UAV_INFO[uav_id]["start_pos"]
        angle_rad = np.deg2rad(angle)
        dir_uav = np.array([np.cos(angle_rad), np.sin(angle_rad), 0])
        v_uav_vector = dir_uav * speed
        
        # 计算投放点和起爆点
        p_drop = uav_start_pos + v_uav_vector * t_drop
        p_detonation = p_drop + v_uav_vector * t_fuse - np.array([0, 0, 0.5 * G * (t_fuse**2)])
        
        # 计算导弹轨迹
        missile_start = MISSILE_INFO[missile_id]["start_pos"]
        dir_missile = (P_FAKE_TARGET - missile_start) / np.linalg.norm(P_FAKE_TARGET - missile_start)
        v_missile_vector = dir_missile * V_MISSILE_SPEED
        
        # 时间参数
        t_det_start = t_drop + t_fuse
        t_impact = np.linalg.norm(P_FAKE_TARGET - missile_start) / V_MISSILE_SPEED
        t_smoke_end = t_det_start + T_SMOKE_DURATION
        
        if t_det_start >= t_impact:
            return 0.0
        
        # 使用质心模型计算遮蔽时间
        dt = 0.1  # 质心模型用较大时间步长
        shielding_time = 0.0
        
        for t in np.arange(t_det_start, min(t_smoke_end, t_impact), dt):
            # 导弹当前位置
            p_missile_now = missile_start + v_missile_vector * t
            
            # 烟幕中心当前位置
            p_smoke_center_now = p_detonation - np.array([0, 0, V_SINK_SPEED * (t - t_det_start)])
            
            # 质心模型遮蔽判断
            if self._is_missile_blocked_centroid(p_missile_now, p_smoke_center_now):
                shielding_time += dt
        
        return shielding_time
    
    def _is_missile_blocked_centroid(self, missile_pos: np.ndarray, smoke_center: np.ndarray) -> bool:
        """质心模型遮蔽判断（来自Q1）"""
        # 计算导弹到目标质心的向量
        missile_to_target = P_TRUE_TARGET_CENTER - missile_pos
        missile_target_distance = np.linalg.norm(missile_to_target)
        
        if missile_target_distance < 1e-9:
            return False
        
        # 导弹到目标的单位方向向量
        direction = missile_to_target / missile_target_distance
        
        # 计算烟幕中心到导弹-目标直线的距离
        missile_to_smoke = smoke_center - missile_pos
        
        # 投影长度
        projection_length = np.dot(missile_to_smoke, direction)
        
        # 检查投影点是否在导弹和目标之间
        if projection_length < 0 or projection_length > missile_target_distance:
            return False
        
        # 计算烟幕中心到直线的距离
        projection_point = missile_pos + projection_length * direction
        distance_to_line = np.linalg.norm(smoke_center - projection_point)
        
        # 如果距离小于烟幕半径，则被遮挡
        return distance_to_line <= R_SMOKE
    
    def _evolve_population_fast(self, population: List[List[float]], fitness_scores: List[float]) -> List[List[float]]:
        """快速种群进化"""
        new_population = []
        
        # 精英保留
        elite_idx = np.argmax(fitness_scores)
        new_population.append(population[elite_idx].copy())
        
        # 生成新个体
        while len(new_population) < len(population):
            # 锦标赛选择
            parent1 = self._tournament_selection(population, fitness_scores)
            parent2 = self._tournament_selection(population, fitness_scores)
            
            # 交叉
            child1, child2 = self._crossover(parent1, parent2)
            
            # 变异
            child1 = self._mutate(child1)
            child2 = self._mutate(child2)
            
            new_population.extend([child1, child2])
        
        return new_population[:len(population)]
    
    def _tournament_selection(self, population: List[List[float]], fitness_scores: List[float], k: int = 3) -> List[float]:
        """锦标赛选择"""
        tournament_indices = random.sample(range(len(population)), k)
        tournament_fitness = [fitness_scores[i] for i in tournament_indices]
        winner_idx = tournament_indices[np.argmax(tournament_fitness)]
        return population[winner_idx].copy()
    
    def _crossover(self, parent1: List[float], parent2: List[float]) -> Tuple[List[float], List[float]]:
        """交叉操作"""
        if random.random() > 0.8:
            return parent1.copy(), parent2.copy()
        
        child1, child2 = parent1.copy(), parent2.copy()
        crossover_point = random.randint(1, len(parent1) - 1)
        
        child1[crossover_point:] = parent2[crossover_point:]
        child2[crossover_point:] = parent1[crossover_point:]
        
        return child1, child2
    
    def _mutate(self, individual: List[float]) -> List[float]:
        """变异操作"""
        mutated = individual.copy()
        mutation_rate = 0.15
        
        for i in range(len(mutated)):
            if random.random() < mutation_rate:
                low, high = self.bounds[i]
                mutated[i] = random.uniform(low, high)
        
        return mutated
    
    def _local_search_step(self, individual: List[float]) -> List[float]:
        """局部搜索步骤"""
        candidate = individual.copy()
        
        # 随机选择一个参数进行小幅调整
        param_idx = random.randint(0, len(candidate) - 1)
        low, high = self.bounds[param_idx]
        range_size = high - low
        
        # 小幅度随机调整
        adjustment = random.uniform(-0.1 * range_size, 0.1 * range_size)
        candidate[param_idx] = np.clip(candidate[param_idx] + adjustment, low, high)
        
        return candidate

class IslandGA:
    """岛屿模型遗传算法（Q4核心算法 - 云端优化版）"""
    
    def __init__(self, missile_id: int, uav_team: List[int]):
        self.missile_id = missile_id
        self.uav_team = uav_team
        self.num_islands = 3
        self.pop_size = 200  # 增加种群规模
        self.generations = 500  # 增加迭代次数
        self.migration_interval = 25  # 调整迁移间隔
        self.migration_rate = 0.2
        self.mutation_rate = 0.25
        
        self.bounds = [(0, 360), (70, 140), (0.1, 60), (0.1, 20)]
        self.toolbox = OptimizationToolbox()
        
        # 初始化岛屿种群
        self.populations = {}
        for uav_id in uav_team:
            self.populations[uav_id] = [self._create_individual() for _ in range(self.pop_size)]
    
    def optimize(self) -> List[Tuple[int, List[float]]]:
        """岛屿模型协同优化"""
        print(f"🏝️  启动岛屿模型协同优化（{len(self.uav_team)}机协同）")
        print(f"   种群规模: {self.pop_size}, 迭代数: {self.generations}")
        
        best_team_strategy = None
        best_team_fitness = -1.0
        
        for gen in range(self.generations):
            # 评估每个岛屿（无人机）
            for uav_id in self.uav_team:
                # 构建上下文：其他无人机的最优策略
                context_partners = []
                for other_uav in self.uav_team:
                    if other_uav != uav_id:
                        best_individual = max(self.populations[other_uav], 
                                            key=lambda ind: self._evaluate_individual_contribution(other_uav, ind, []))
                        context_partners.append((other_uav, best_individual))
                
                # 评估当前无人机种群
                fitness_scores = []
                for individual in self.populations[uav_id]:
                    contribution = self._evaluate_individual_contribution(uav_id, individual, context_partners)
                    fitness_scores.append(contribution)
                
                # 进化该岛屿
                self.populations[uav_id] = self._evolve_island(self.populations[uav_id], fitness_scores)
            
            # 岛屿间迁移
            if (gen + 1) % self.migration_interval == 0:
                self._migrate_islands()
            
            # 评估当前团队表现
            current_team = [(uav_id, max(self.populations[uav_id], 
                                       key=lambda ind: self._evaluate_individual_contribution(uav_id, ind, [])))
                           for uav_id in self.uav_team]
            
            team_fitness = self._evaluate_team_strategy(current_team)
            
            if team_fitness > best_team_fitness:
                best_team_fitness = team_fitness
                best_team_strategy = [(uav_id, strategy.copy()) for uav_id, strategy in current_team]
            
            if gen % 50 == 0 or gen == self.generations - 1:
                print(f"    第{gen+1}代: 团队协同效果 = {team_fitness:.4f}s")
        
        print(f"    岛屿模型优化完成，最终效果: {best_team_fitness:.4f}s")
        return best_team_strategy
    
    def _create_individual(self) -> List[float]:
        """创建个体"""
        return [random.uniform(low, high) for low, high in self.bounds]
    
    def _evaluate_individual_contribution(self, uav_id: int, individual: List[float], 
                                        context_partners: List[Tuple[int, List[float]]]) -> float:
        """评估个体的边际贡献度"""
        team_strategy = context_partners + [(uav_id, individual)]
        with_individual = self._evaluate_team_strategy(team_strategy)
        without_individual = self._evaluate_team_strategy(context_partners)
        return with_individual - without_individual
    
    def _evaluate_team_strategy(self, team_strategy: List[Tuple[int, List[float]]]) -> float:
        """评估团队策略效果"""
        if not team_strategy:
            return 0.0
        
        # 使用质心模型计算协同效果
        total_shielding_time = 0.0
        
        # 计算导弹轨迹
        missile_start = MISSILE_INFO[self.missile_id]["start_pos"]
        dir_missile = (P_FAKE_TARGET - missile_start) / np.linalg.norm(P_FAKE_TARGET - missile_start)
        v_missile_vector = dir_missile * V_MISSILE_SPEED
        t_impact = np.linalg.norm(P_FAKE_TARGET - missile_start) / V_MISSILE_SPEED
        
        # 收集所有烟幕弹信息
        smoke_events = []
        for uav_id, strategy in team_strategy:
            angle, speed, t_drop, t_fuse = strategy
            uav_start_pos = UAV_INFO[uav_id]["start_pos"]
            angle_rad = np.deg2rad(angle)
            dir_uav = np.array([np.cos(angle_rad), np.sin(angle_rad), 0])
            v_uav_vector = dir_uav * speed
            
            p_drop = uav_start_pos + v_uav_vector * t_drop
            p_detonation = p_drop + v_uav_vector * t_fuse - np.array([0, 0, 0.5 * G * (t_fuse**2)])
            t_det_start = t_drop + t_fuse
            t_smoke_end = t_det_start + T_SMOKE_DURATION
            
            if t_det_start < t_impact:
                smoke_events.append((p_detonation, t_det_start, min(t_smoke_end, t_impact)))
        
        if not smoke_events:
            return 0.0
        
        # 模拟遮蔽过程
        t_start = min(event[1] for event in smoke_events)
        t_end = max(event[2] for event in smoke_events)
        dt = 0.1
        
        for t in np.arange(t_start, t_end, dt):
            if t >= t_impact:
                break
                
            p_missile_now = missile_start + v_missile_vector * t
            is_blocked = False
            
            for p_det, t_det_start, t_smoke_e in smoke_events:
                if t_det_start <= t < t_smoke_e:
                    p_smoke_center_now = p_det - np.array([0, 0, V_SINK_SPEED * (t - t_det_start)])
                    if self.toolbox._is_missile_blocked_centroid(p_missile_now, p_smoke_center_now):
                        is_blocked = True
                        break
            
            if is_blocked:
                total_shielding_time += dt
        
        return total_shielding_time
    
    def _evolve_island(self, population: List[List[float]], fitness_scores: List[float]) -> List[List[float]]:
        """进化单个岛屿"""
        new_population = []
        
        # 精英保留
        elite_idx = np.argmax(fitness_scores)
        new_population.append(population[elite_idx].copy())
        
        # 生成新个体
        while len(new_population) < len(population):
            parent1 = self._tournament_selection(population, fitness_scores)
            parent2 = self._tournament_selection(population, fitness_scores)
            
            child = self._crossover_and_mutate(parent1, parent2)
            new_population.append(child)
        
        return new_population[:len(population)]
    
    def _migrate_islands(self):
        """岛屿间迁移"""
        num_to_migrate = max(1, int(self.pop_size * self.migration_rate))
        
        # 收集每个岛屿的精英
        elites = {}
        for uav_id in self.uav_team:
            # 简化评估选择精英
            fitness_scores = [random.random() for _ in self.populations[uav_id]]
            elite_indices = np.argsort(fitness_scores)[-num_to_migrate:]
            elites[uav_id] = [self.populations[uav_id][i] for i in elite_indices]
        
        # 环形迁移
        uav_list = list(self.uav_team)
        for i, uav_id in enumerate(uav_list):
            source_uav = uav_id
            target_uav = uav_list[(i + 1) % len(uav_list)]
            
            # 替换目标岛屿的最差个体
            fitness_scores = [random.random() for _ in self.populations[target_uav]]
            worst_indices = np.argsort(fitness_scores)[:num_to_migrate]
            
            for j, worst_idx in enumerate(worst_indices):
                if j < len(elites[source_uav]):
                    self.populations[target_uav][worst_idx] = elites[source_uav][j]
    
    def _tournament_selection(self, population: List[List[float]], fitness_scores: List[float], k: int = 3) -> List[float]:
        """锦标赛选择"""
        tournament_indices = random.sample(range(len(population)), k)
        tournament_fitness = [fitness_scores[i] for i in tournament_indices]
        winner_idx = tournament_indices[np.argmax(tournament_fitness)]
        return population[winner_idx].copy()
    
    def _crossover_and_mutate(self, parent1: List[float], parent2: List[float]) -> List[float]:
        """交叉和变异"""
        child = parent1.copy()
        
        # 交叉
        if random.random() < 0.8:
            crossover_point = random.randint(1, len(parent1) - 1)
            child[crossover_point:] = parent2[crossover_point:]
        
        # 变异
        for i in range(len(child)):
            if random.random() < self.mutation_rate:
                low, high = self.bounds[i]
                child[i] = random.uniform(low, high)
        
        return child
