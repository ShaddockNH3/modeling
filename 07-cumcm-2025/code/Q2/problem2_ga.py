# problem2_ga.py
# 验证GA在质心模型上找到的最优解, 在更真实的圆柱模型上的表现

import numpy as np
import time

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
P_TRUE_TARGET_CENTER = P_CYLINDER_BASE_CENTER + np.array([0, 0, H_CYLINDER / 2]) # 质心

# --- 2. 两种不同精度的评估函数 ---

# a. 质心代理模型评估函数 (GA优化时使用的)
def calculate_time_centroid(strategy):
    # 这个函数与 problem2_ga_final.py 中的函数完全相同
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

# b. 动态轮廓高精度模型评估函数 (最终检验用的)
def calculate_time_cylinder_dual(strategy):
    # 这个函数的主体移植自 problem1_final_model.py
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
    total_partial_time = 0.0
    total_complete_time = 0.0
    t_impact = np.linalg.norm(P_FAKE_TARGET - P_M1_START) / V_M1_SPEED
    t_sim_end = min(t_smoke_end, t_impact)
    if t_detonation_start >= t_sim_end: return 0.0, 0.0
    
    # 动态轮廓点生成函数 (内嵌)
    def get_dynamic_silhouette_points(missile_pos, num_points_circle=16, num_points_line=8):
        # ... (此处省略函数的完整代码, 与上一个回答中的完全相同)
        c_xy = P_CYLINDER_BASE_CENTER[:2]
        m_xy = missile_pos[:2]
        v_cm = m_xy - c_xy
        d_sq = np.dot(v_cm, v_cm)
        if d_sq <= R_CYLINDER**2:
             thetas = np.linspace(0, 2 * np.pi, num_points_circle)
             points_xy = c_xy + R_CYLINDER * np.array([np.cos(thetas), np.sin(thetas)]).T
             top_points = np.hstack([points_xy, np.full((len(points_xy), 1), H_CYLINDER)])
             bottom_points = np.hstack([points_xy, np.zeros((len(points_xy), 1))])
             return np.vstack([top_points, bottom_points])
        d = np.sqrt(d_sq)
        r = R_CYLINDER
        v_cm_norm = v_cm / d
        cos_theta = r / d
        sin_theta = np.sqrt(d_sq - r**2) / d
        rot1 = np.array([[cos_theta, -sin_theta], [sin_theta, cos_theta]])
        rot2 = np.array([[cos_theta, sin_theta], [-sin_theta, cos_theta]])
        vec_to_tangent_pt1 = r * (rot1 @ v_cm_norm)
        vec_to_tangent_pt2 = r * (rot2 @ v_cm_norm)
        tangent_pt1_xy = c_xy + vec_to_tangent_pt1
        tangent_pt2_xy = c_xy + vec_to_tangent_pt2
        points = []
        for z in np.linspace(0, H_CYLINDER, num_points_line):
            points.append(np.array([tangent_pt1_xy[0], tangent_pt1_xy[1], z]))
            points.append(np.array([tangent_pt2_xy[0], tangent_pt2_xy[1], z]))
        for theta in np.linspace(0, 2 * np.pi, num_points_circle):
            point_xy = c_xy + R_CYLINDER * np.array([np.cos(theta), np.sin(theta)])
            points.append(np.array([point_xy[0], point_xy[1], 0]))
            points.append(np.array([point_xy[0], point_xy[1], H_CYLINDER]))
        return np.array(points)

    for t in np.arange(t_detonation_start, t_sim_end, dt):
        p_missile_now = get_pos_missile(t)
        p_smoke_center_now = p_detonation - np.array([0, 0, V_SINK_SPEED * (t - t_detonation_start)])
        target_points_now = get_dynamic_silhouette_points(p_missile_now)
        num_total_points = len(target_points_now)
        blocked_points_count = 0
        for target_point in target_points_now:
            A, B, P = p_missile_now, target_point, p_smoke_center_now
            AB, AP = B - A, P - A
            len_sq_AB = np.dot(AB, AB)
            if len_sq_AB < 1e-9: continue
            t_proj = np.dot(AP, AB) / len_sq_AB
            if t_proj < 0: dist_sq = np.dot(AP, AP)
            elif t_proj > 1: dist_sq = np.dot(P - B, P - B)
            else: dist_sq = np.dot(AP, AP) - (t_proj**2) * len_sq_AB
            if dist_sq <= R_SMOKE**2:
                blocked_points_count += 1
        if blocked_points_count > 0:
            total_partial_time += dt
        if blocked_points_count == num_total_points:
            total_complete_time += dt
    return total_partial_time, total_complete_time

# --- 3. 执行最终验证 ---
if __name__ == "__main__":
    # 这是我们用GA在质心模型上找到的最优策略
    ga_optimal_strategy = [177.71, 80.34, 0.16, 2.68]

    print("--- 开始最终验证 ---")
    print(f"待验证策略: 角度={ga_optimal_strategy[0]:.2f}, 速度={ga_optimal_strategy[1]:.2f}, 投放={ga_optimal_strategy[2]:.2f}, 引信={ga_optimal_strategy[3]:.2f}")
    
    start_time = time.time()
    
    # 1. 在质心模型上复现GA的分数
    score_on_centroid_model = calculate_time_centroid(ga_optimal_strategy)
    
    # 2. 在高精度圆柱模型上进行最终检验
    score_partial, score_complete = calculate_time_cylinder_dual(ga_optimal_strategy)
    
    run_time = time.time() - start_time
    print(f"\n验证完成, 耗时: {run_time:.2f}s")
    
    print("\n\n--- 问题二：最优策略精度验证结果 ---")
    print("="*65)
    print("评估模型                 | 遮蔽类型     | 最终有效时长 (s)")
    print("-------------------------|--------------|--------------------")
    print(f"质心代理模型 (GA寻优时使用) | --           | {score_on_centroid_model:.4f}")
    print(f"动态轮廓模型 (高精度检验)   | 部分遮蔽     | {score_partial:.4f}")
    print(f"动态轮廓模型 (高精度检验)   | 完全遮蔽     | {score_complete:.4f}")
    print("="*65)