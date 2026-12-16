# problem2_brute_force.py
# 问题二：使用经过优化的暴力网格搜索求解最优策略

import numpy as np
import time

# --- 1. 初始化战场参数 ---
G = 9.8
P_M1_START = np.array([20000.0, 0.0, 2000.0])
V_M1_SPEED = 300.0
P_FY1_START = np.array([17800.0, 0.0, 1800.0])
P_FAKE_TARGET = np.array([0.0, 0.0, 0.0])
P_TRUE_TARGET_CENTER = np.array([0.0, 200.0, 5.0])
R_SMOKE = 10.0
V_SINK_SPEED = 3.0
T_SMOKE_DURATION = 20.0

# --- 2. 核心：评估函数 (将问题一的逻辑封装) ---
def calculate_obscuration_time(strategy):
    """
    输入一个策略，返回最终的有效遮蔽时长。
    strategy = [flight_angle_deg, flight_speed, t_drop, t_fuse]
    """
    flight_angle_deg, flight_speed, t_drop, t_fuse = strategy
    
    # a. 根据策略计算无人机速度向量
    flight_angle_rad = np.deg2rad(flight_angle_deg)
    dir_fy1 = np.array([np.cos(flight_angle_rad), np.sin(flight_angle_rad), 0])
    v_fy1_vector = dir_fy1 * flight_speed
    
    # b. 导弹运动模型
    dir_m1 = (P_FAKE_TARGET - P_M1_START) / np.linalg.norm(P_FAKE_TARGET - P_M1_START)
    v_m1_vector = dir_m1 * V_M1_SPEED
    
    def get_pos_missile(t): return P_M1_START + v_m1_vector * t
    def get_pos_drone(t): return P_FY1_START + v_fy1_vector * t

    # c. 烟幕弹关键节点
    p_drop = get_pos_drone(t_drop)
    p_detonation = p_drop + v_fy1_vector * t_fuse - np.array([0, 0, 0.5 * G * (t_fuse**2)])
    t_detonation_start = t_drop + t_fuse
    t_smoke_end = t_detonation_start + T_SMOKE_DURATION
    
    # d. 仿真与判断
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
        if len_sq_AB == 0: continue
        
        t_proj = np.dot(AP, AB) / len_sq_AB
        
        if t_proj < 0: dist_sq = np.dot(AP, AP)
        elif t_proj > 1: dist_sq = np.dot(P - B, P - B)
        else: dist_sq = np.dot(AP, AP) - (t_proj**2) * len_sq_AB
            
        if dist_sq <= R_SMOKE**2:
            total_effective_time += dt
            
    return total_effective_time

# --- 3. 方案：暴力搜索 ---
def brute_force_search():
    print("开始执行方案：优化后的暴力搜索...")
    start_time = time.time()
    
    best_strategy = None
    max_time = -1.0
    eval_count = 0
    
    # 定义搜索网格
    # FY1(17800,0) -> 假目标(0,0) 的方向是180度
    # 根据我们的思考, 锁定在180度左右偏移5度内搜索
    angles = np.linspace(175, 185, 5)  # [175, 177.5, 180, 182.5, 185] 共5个角度
    speeds = np.linspace(70, 140, 8)   # 70, 80, ..., 140 共8个速度
    drop_times = np.linspace(1, 30, 15) # 1, 3, ..., 30 共15个时间点
    fuse_times = np.linspace(1, 15, 15) # 1, 2, ..., 15 共15个时间点

    total_combinations = len(angles) * len(speeds) * len(drop_times) * len(fuse_times)
    print(f"搜索空间已锁定, 预计评估次数: {total_combinations}")
    
    # 四重循环遍历
    for angle in angles:
        for speed in speeds:
            for drop_time in drop_times:
                for fuse_time in fuse_times:
                    strategy = [angle, speed, drop_time, fuse_time]
                    current_time = calculate_obscuration_time(strategy)
                    eval_count += 1
                    
                    if current_time > max_time:
                        max_time = current_time
                        best_strategy = strategy
                        print(f"新最优解: 时间={max_time:.4f}s, 策略={best_strategy}, 进度:{eval_count}/{total_combinations}")

    run_time = time.time() - start_time
    print("\n暴力搜索完成.")
    
    return max_time, best_strategy, eval_count, run_time

# --- 4. 执行并输出结果 ---
if __name__ == "__main__":
    bf_time, bf_strat, bf_evals, bf_runtime = brute_force_search()

    print("\n\n--- 问题二：暴力搜索最优解 ---")
    print("="*50)
    print(f"最优遮蔽时长: {bf_time:.4f} s")
    print(f"函数评估次数: {bf_evals} 次")
    print(f"计算总耗时: {bf_runtime:.2f} s")
    print("--- 最优策略参数 ---")
    print(f"  - 飞行角度: {bf_strat[0]:.2f} 度")
    print(f"  - 飞行速度: {bf_strat[1]:.2f} m/s")
    print(f"  - 投放时间: {bf_strat[2]:.2f} s")
    print(f"  - 引信时间: {bf_strat[3]:.2f} s")
    print("="*50)