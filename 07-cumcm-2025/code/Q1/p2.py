# problem1_final_validation.py
# 问题一：使用问题二找到的最优策略进行高精度验证 (勘误版)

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
P_CYLINDER_BASE_CENTER = np.array([0.0, 200.0, 5.0])

# --- ✨【核心】使用您指定的、来自问题二的最优策略参数 ---
FLIGHT_ANGLE_DEG = 177.71  # 飞行角度 (度)
V_FY1_SPEED = 80.34       # 飞行速度 (m/s)
T_DROP = 0.16             # 投放时间 (s)
T_FUSE = 2.68             # 引信时间 (s)
# ----------------------------------------------------

# --- 2. 运动轨迹建模 ---
dir_m1 = (P_FAKE_TARGET - P_M1_START) / np.linalg.norm(P_FAKE_TARGET - P_M1_START)
V_M1_VECTOR = dir_m1 * V_M1_SPEED

flight_angle_rad = np.deg2rad(FLIGHT_ANGLE_DEG)
dir_fy1 = np.array([np.cos(flight_angle_rad), np.sin(flight_angle_rad), 0])
V_FY1_VECTOR = dir_fy1 * V_FY1_SPEED

def get_pos_missile(t): return P_M1_START + V_M1_VECTOR * t
def get_pos_drone(t): return P_FY1_START + V_FY1_VECTOR * t

# --- 3. 计算烟幕弹关键节点 ---
p_drop = get_pos_drone(T_DROP)
# ✨【核心勘误】使用正确的全局变量 T_FUSE
p_detonation = p_drop + V_FY1_VECTOR * T_FUSE - np.array([0, 0, 0.5 * G * (T_FUSE**2)])
t_detonation_start = T_DROP + T_FUSE
t_smoke_end = t_detonation_start + T_SMOKE_DURATION

# --- 动态轮廓点生成函数 (我们最精确的模型) ---
def get_dynamic_silhouette_points(missile_pos, num_points_circle=16, num_points_line=8):
    c_xy = P_CYLINDER_BASE_CENTER[:2]
    m_xy = missile_pos[:2]
    v_cm = m_xy - c_xy
    d_sq = np.dot(v_cm, v_cm)
    r = R_CYLINDER
    if d_sq <= r**2:
        thetas = np.linspace(0, 2 * np.pi, num_points_circle)
        points_xy = c_xy + r * np.array([np.cos(thetas), np.sin(thetas)]).T
        top_points = np.hstack([points_xy, np.full((len(points_xy), 1), H_CYLINDER)])
        bottom_points = np.hstack([points_xy, np.zeros((len(points_xy), 1))])
        return np.vstack([top_points, bottom_points])
    d = np.sqrt(d_sq)
    v_cm_norm = v_cm / d
    cos_theta, sin_theta = r / d, np.sqrt(d_sq - r**2) / d
    rot1 = np.array([[cos_theta, -sin_theta], [sin_theta, cos_theta]])
    rot2 = np.array([[cos_theta, sin_theta], [-sin_theta, cos_theta]])
    vec_to_tangent_pt1 = r * (rot1 @ v_cm_norm)
    vec_to_tangent_pt2 = r * (rot2 @ v_cm_norm)
    tangent_pt1_xy, tangent_pt2_xy = c_xy + vec_to_tangent_pt1, c_xy + vec_to_tangent_pt2
    points = []
    for z in np.linspace(0, H_CYLINDER, num_points_line):
        points.append(np.array([tangent_pt1_xy[0], tangent_pt1_xy[1], z]))
        points.append(np.array([tangent_pt2_xy[0], tangent_pt2_xy[1], z]))
    for theta in np.linspace(0, 2 * np.pi, num_points_circle):
        point_xy = c_xy + R_CYLINDER * np.array([np.cos(theta), np.sin(theta)])
        points.append(np.array([point_xy[0], point_xy[1], 0]))
        points.append(np.array([point_xy[0], point_xy[1], H_CYLINDER]))
    return np.array(points)

# --- 4. 主程序：离散化仿真与【双重标准】遮蔽判断 ---
if __name__ == "__main__":
    print("--- 正在使用指定策略进行高精度仿真 (勘误版) ---")
    start_time = time.time()
    
    dt = 0.01
    total_partial_time = 0.0
    total_complete_time = 0.0
    t_impact = np.linalg.norm(P_FAKE_TARGET - P_M1_START) / V_M1_SPEED
    t_sim_start = t_detonation_start
    t_sim_end = min(t_smoke_end, t_impact)

    for t in np.arange(t_sim_start, t_sim_end, dt):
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
            
    run_time = time.time() - start_time
    print(f"仿真完成, 耗时: {run_time:.2f}s")
    
    # --- 5. 输出结果 ---
    print("\n\n--- 指定策略高精度验证结果 ---")
    print("="*65)
    print("评估模型                 | 遮蔽类型     | 最终有效时长 (s)")
    print("-------------------------|--------------|--------------------")
    print(f"动态轮廓模型 (高精度检验)   | 部分遮蔽     | {total_partial_time:.4f}")
    print(f"动态轮廓模型 (高精度检验)   | 完全遮蔽     | {total_complete_time:.4f}")
    print("="*65)
    print("\n--- 关键节点信息 ---")
    print(f"无人机投放点坐标: ({p_drop[0]:.2f}, {p_drop[1]:.2f}, {p_drop[2]:.2f})")
    print(f"烟幕弹引爆点坐标: ({p_detonation[0]:.2f}, {p_detonation[1]:.2f}, {p_detonation[2]:.2f})")
    print(f"烟幕云生效时间窗口: [{t_detonation_start:.2f}s, {t_sim_end:.2f}s]")
