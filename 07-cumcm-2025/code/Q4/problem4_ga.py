# problem4_ga.py
# 问题四：3架无人机协同干扰，在“质心模型”上优化，并清爽地输出到终端

import numpy as np
import time
from scipy.optimize import differential_evolution

# --- 1. 初始化战场参数 ---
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

# --- 2. 核心评估函数 (适配问题四, 质心模型) ---
def calculate_time_centroid_q4(full_strategy):
    # (函数体与上一个版本完全相同, 此处省略以保持简洁)
    # (您只需将 problem4_ga_centroid.py 中的函数完整复制到这里即可)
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

# --- 3. ✨【核心改造】清爽的终端输出函数 ---
def print_results_terminal(best_strategy, total_time):
    """将最优策略清晰地打印到终端"""
    print("\n\n--- 问题四：最优协同策略详情 ---")
    print("="*60)
    print(f"协同后总遮蔽时长: {total_time:.4f} s")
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

# --- 4. 主程序 ---
if __name__ == "__main__":
    start_time_total = time.time()
    
    bounds = [
        (0, 360), (70, 140), (0.1, 50), (0.1, 20),
        (0, 360), (70, 140), (0.1, 50), (0.1, 20),
        (0, 360), (70, 140), (0.1, 50), (0.1, 20),
    ]

    eval_count = [0]
    best_fitness = [-np.inf]
    
    def objective_func(strategy):
        eval_count[0] += 1
        fitness = calculate_time_centroid_q4(strategy)
        if fitness > best_fitness[0]:
            best_fitness[0] = fitness
            print(f"  评估次数: {eval_count[0]}, 发现新最优时长: {fitness:.4f}s")
        return -fitness

    # 增加种群和迭代次数以应对高维问题
    result = differential_evolution(objective_func, bounds, maxiter=200, popsize=12*10, disp=False, polish=True)
    
    best_strategy = result.x
    final_total_time = -result.fun
    
    end_time_total = time.time()
    
    print("\n--- 优化过程摘要 ---")
    print(f"函数总评估次数: {eval_count[0]} 次")
    print(f"计算总耗时: {end_time_total - start_time_total:.2f} s")
    
    # 调用新的打印函数
    print_results_terminal(best_strategy, final_total_time)
