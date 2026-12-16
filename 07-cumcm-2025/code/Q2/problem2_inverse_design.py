# problem2_inverse_design.py
# 问题二：基于“逆向设计”思想的求解方法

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

# 预计算导弹速度向量和击中时间
dir_m1 = (P_FAKE_TARGET - P_M1_START) / np.linalg.norm(P_FAKE_TARGET - P_M1_START)
V_M1_VECTOR = dir_m1 * V_M1_SPEED
T_IMPACT = np.linalg.norm(P_FAKE_TARGET - P_M1_START) / V_M1_SPEED

# --- 2. 核心函数 ---

# a. 导弹位置函数
def get_pos_missile(t):
    return P_M1_START + V_M1_VECTOR * t

# b. 逆向求解函数
def inverse_solve(t_det, lam):
    """
    输入一个理想引爆事件 (t_det, lambda), 尝试反解出可行的无人机策略。
    返回 (is_feasible, strategy)
    """
    # 1. 计算理想引爆点
    p_m1_at_det = get_pos_missile(t_det)
    p_det_ideal = (1 - lam) * p_m1_at_det + lam * P_TRUE_TARGET_CENTER
    
    # 2. 可行性检验1: 引爆点必须在无人机下方
    if P_FY1_START[2] <= p_det_ideal[2]:
        return False, None
        
    # 3. 反解必需的引信时间 t_fuse
    t_fuse_sq = 2 * (P_FY1_START[2] - p_det_ideal[2]) / G
    if t_fuse_sq < 0: return False, None # 以防万一
    t_fuse = np.sqrt(t_fuse_sq)
    
    # 4. 反解必需的投放时间 t_drop
    t_drop = t_det - t_fuse
    if t_drop <= 0: # 必须在任务开始后投放
        return False, None
    
    # 5. 反解必需的无人机速度向量
    vec_term = p_det_ideal - P_FY1_START + np.array([0, 0, 0.5 * G * (t_fuse**2)])
    v_fy1_vector = vec_term / t_det
    
    # 6. 可行性检验2: 速率必须在[70, 140]区间内
    speed = np.linalg.norm(v_fy1_vector)
    if not (70 <= speed <= 140):
        return False, None
        
    # 7. 组装策略
    angle = np.rad2deg(np.arctan2(v_fy1_vector[1], v_fy1_vector[0]))
    strategy = [angle, speed, t_drop, t_fuse]
    
    return True, strategy

# c. 评估函数 (与之前相同, 用于评估可行策略的最终得分)
def calculate_obscuration_time(strategy):
    # 此函数与之前的版本完全相同, 这里省略以保持简洁
    # You can copy the full function from problem2_ga_final.py
    flight_angle_deg, flight_speed, t_drop, t_fuse = strategy
    flight_angle_rad = np.deg2rad(flight_angle_deg)
    dir_fy1 = np.array([np.cos(flight_angle_rad), np.sin(flight_angle_rad), 0])
    v_fy1_vector = dir_fy1 * flight_speed
    def get_pos_drone(t): return P_FY1_START + v_fy1_vector * t
    p_drop = get_pos_drone(t_drop)
    p_detonation = p_drop + v_fy1_vector * t_fuse - np.array([0, 0, 0.5 * G * (t_fuse**2)])
    t_detonation_start = t_drop + t_fuse
    t_smoke_end = t_detonation_start + T_SMOKE_DURATION
    dt = 0.01
    total_effective_time = 0.0
    t_sim_end = min(t_smoke_end, T_IMPACT)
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

# --- 3. 执行2D网格搜索 ---
if __name__ == "__main__":
    print("开始执行：基于逆向设计的2D网格搜索...")
    start_time = time.time()
    
    best_time = -1.0
    best_strategy = None
    best_ideal_event = None
    eval_count = 0
    
    # 定义搜索网格
    t_det_range = np.linspace(2.0, 15.0, 50)  # 搜索2-15秒内的引爆时刻
    lambda_range = np.linspace(0.0, 0.3, 30) # 搜索靠近导弹的视线位置 (lambda太大物理不可行)

    total_combinations = len(t_det_range) * len(lambda_range)
    print(f"2D搜索空间大小: {len(t_det_range)} x {len(lambda_range)} = {total_combinations} 个理想事件")

    for t_det in t_det_range:
        for lam in lambda_range:
            eval_count += 1
            is_feasible, strategy = inverse_solve(t_det, lam)
            
            if is_feasible:
                # 如果策略可行, 才进行完整的仿真评估
                current_time = calculate_obscuration_time(strategy)
                if current_time > best_time:
                    best_time = current_time
                    best_strategy = strategy
                    best_ideal_event = (t_det, lam)
                    print(f"  评估次数: {eval_count}, 发现新最优时长: {best_time:.4f} s")

    run_time = time.time() - start_time
    
    print("\n\n--- 问题二：逆向设计最优解 ---")
    print("="*50)
    print(f"最优遮蔽时长: {best_time:.4f} s")
    print(f"函数评估次数: {eval_count} 次")
    print(f"计算总耗时: {run_time:.2f} s")
    print("--- 对应的理想引爆事件 ---")
    print(f"  - 理想引爆时刻: {best_ideal_event[0]:.2f} s")
    print(f"  - 视线相对位置 (lambda): {best_ideal_event[1]:.2f}")
    print("--- 反解出的最优策略参数 ---")
    print(f"  - 飞行角度: {best_strategy[0]:.2f} 度")
    print(f"  - 飞行速度: {best_strategy[1]:.2f} m/s")
    print(f"  - 投放时间: {best_strategy[2]:.2f} s")
    print(f"  - 引信时间: {best_strategy[3]:.2f} s")
    print("="*50)