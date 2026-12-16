# problem3_final_tuning.py
# 问题三：GA+Nelder-Mead混合算法的终极调参版

import numpy as np
import time
from scipy.optimize import differential_evolution, minimize

# --- 1. 初始化战场参数与核心评估函数 ---
# (函数本身保持不变，请从之前的代码中完整复制)
G = 9.8
P_M1_START = np.array([20000.0, 0.0, 2000.0])
V_M1_SPEED = 300.0
P_FY1_START = np.array([17800.0, 0.0, 1800.0])
P_FAKE_TARGET = np.array([0.0, 0.0, 0.0])
R_SMOKE = 10.0
V_SINK_SPEED = 3.0
T_SMOKE_DURATION = 20.0
P_TRUE_TARGET_CENTER = np.array([0.0, 200.0, 5.0])

def calculate_total_shielding_time(strategy):
    flight_angle_deg, flight_speed, t_drop1, t_fuse1, delta_t2, t_fuse2, delta_t3, t_fuse3 = strategy
    t_drop2 = t_drop1 + delta_t2
    t_drop3 = t_drop2 + delta_t3
    full_strategy = [flight_angle_deg, flight_speed, t_drop1, t_fuse1, t_drop2, t_fuse2, t_drop3, t_fuse3]
    _, _, t_d1, t_f1, t_d2, t_f2, t_d3, t_f3 = full_strategy
    if not (70 <= flight_speed <= 140): return 0.0
    if any(t < 0.1 for t in [t_d1, t_f1, t_d2, t_f2, t_d3, t_f3]): return 0.0
    flight_angle_rad = np.deg2rad(flight_angle_deg)
    dir_fy1 = np.array([np.cos(flight_angle_rad), np.sin(flight_angle_rad), 0])
    v_fy1_vector = dir_fy1 * flight_speed
    dir_m1 = (P_FAKE_TARGET - P_M1_START) / np.linalg.norm(P_FAKE_TARGET - P_M1_START)
    v_m1_vector = dir_m1 * V_M1_SPEED
    t_impact = np.linalg.norm(P_FAKE_TARGET - P_M1_START) / V_M1_SPEED
    smoke_bombs = [(t_d1, t_f1), (t_d2, t_f2), (t_d3, t_f3)]
    bomb_params = []
    for t_drop, t_fuse in smoke_bombs:
        p_drop = P_FY1_START + v_fy1_vector * t_drop
        p_detonation = p_drop + v_fy1_vector * t_fuse - np.array([0, 0, 0.5 * G * (t_fuse**2)])
        t_detonation_start = t_drop + t_fuse
        t_smoke_end = t_detonation_start + T_SMOKE_DURATION
        if t_detonation_start < t_impact:
            bomb_params.append((p_detonation, t_detonation_start, min(t_smoke_end, t_impact)))
    if not bomb_params: return 0.0
    all_start_times = [p[1] for p in bomb_params]
    all_end_times = [p[2] for p in bomb_params]
    t_sim_start, t_sim_end = min(all_start_times), max(all_end_times)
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
    return np.sum(is_shielded_array) * dt

# --- 3. 主程序 ---
if __name__ == "__main__":
    start_time_total = time.time()
    
    # --- 阶段一：GA全局搜索 ---
    print("--- 阶段一：开始GA全局搜索 (终极调参) ---")
    
    bounds = [
        (170, 190), (70, 140), (0.1, 15), (1.0, 10.0),
        (1.0, 20.0), (1.0, 10.0), (1.0, 20.0), (1.0, 10.0)
    ]
    
    def objective_func_ga(strategy):
        return -calculate_total_shielding_time(strategy)
        
    # ✨【核心改造】调整进化策略和参数
    ga_result = differential_evolution(
        objective_func_ga, 
        bounds, 
        maxiter=400, 
        popsize=60, 
        disp=True,
        strategy='randtobest1exp', # 采用更具探索性的策略
        recombination=0.9,      # 提高基因融合度
        mutation=(0.5, 1.5)       # 保持一个较宽的变异范围
    )
    
    ga_best_strategy_encoded = ga_result.x
    ga_best_time = -ga_result.fun
    
    print(f"--- GA全局搜索完成 ---")
    print(f"GA找到的最优时长: {ga_best_time:.4f}s")
    
    # --- 阶段二：Nelder-Mead局部精炼 ---
    print("\n--- 阶段二：开始Nelder-Mead局部精炼 (自适应) ---")
    
    def objective_func_nm(strategy):
        return -calculate_total_shielding_time(strategy)

    initial_guess = ga_best_strategy_encoded
    
    # ✨【核心改造】启用Nelder-Mead的自适应模式
    nm_result = minimize(
        objective_func_nm, 
        initial_guess, 
        method='Nelder-Mead', 
        options={'xatol': 1e-6, 'fatol': 1e-6, 'disp': True, 'adaptive': True}
    )
    
    nm_best_strategy_encoded = nm_result.x
    nm_best_time = -nm_result.fun
    
    print("--- Nelder-Mead局部精炼完成 ---")

    # --- 结果汇总 ---
    final_strategy_decoded = nm_best_strategy_encoded.copy()
    final_strategy_decoded[4] = final_strategy_decoded[2] + final_strategy_decoded[4]
    final_strategy_decoded[6] = final_strategy_decoded[4] + final_strategy_decoded[6]

    end_time_total = time.time()
    
    print("\n\n--- 问题三：终极调参最终解 ---")
    print("="*60)
    print(f"GA粗搜结果: {ga_best_time:.4f} s")
    print(f"Nelder-Mead精炼后最终结果: {nm_best_time:.4f} s")
    print(f"计算总耗时: {end_time_total - start_time_total:.2f} s")
    print("\n--- 最优策略参数 (解码后) ---")
    # ... (打印部分不变)
    print(f"  - 飞行角度: {final_strategy_decoded[0]:.2f} 度")
    print(f"  - 飞行速度: {final_strategy_decoded[1]:.2f} m/s")
    print(f"  - 第1枚弹投放: {final_strategy_decoded[2]:.3f}s, 引信: {final_strategy_decoded[3]:.3f}s")
    print(f"  - 第2枚弹投放: {final_strategy_decoded[4]:.3f}s, 引信: {final_strategy_decoded[5]:.3f}s")
    print(f"  - 第3枚弹投放: {final_strategy_decoded[6]:.3f}s, 引信: {final_strategy_decoded[7]:.3f}s")
    print("="*60)