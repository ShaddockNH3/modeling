# problem3_final_report.py
# 问题三：生成符合最终报告格式的高精度验证结果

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

# --- 2. 核心：高精度评估函数库 ---

# a. 动态轮廓点生成函数 (我们最精确的模型)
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

# b. 计算【单枚】烟幕弹的【双重标准】遮蔽时长
def calculate_single_bomb_time_cylinder(single_strategy):
    flight_angle_deg, flight_speed, t_drop, t_fuse = single_strategy
    # ... (内部逻辑与 problem1_final_model.py 的主循环完全相同)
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
    total_partial_time, total_complete_time = 0.0, 0.0
    t_impact = np.linalg.norm(P_FAKE_TARGET - P_M1_START) / V_M1_SPEED
    t_sim_end = min(t_smoke_end, t_impact)
    if t_detonation_start >= t_sim_end: return 0.0, 0.0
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
        if blocked_points_count > 0: total_partial_time += dt
        if blocked_points_count == num_total_points: total_complete_time += dt
    return total_partial_time, total_complete_time

# c. 计算【三枚】烟幕弹协同作用下的【双重标准】总遮蔽时长
def calculate_total_time_cylinder_dual_q3(full_strategy):
    # ... (内部逻辑与 problem3_validate_on_cylinder.py 中的完全相同)
    flight_angle_deg, flight_speed, t_d1, t_f1, t_d2, t_f2, t_d3, t_f3 = full_strategy
    flight_angle_rad = np.deg2rad(flight_angle_deg)
    dir_fy1 = np.array([np.cos(flight_angle_rad), np.sin(flight_angle_rad), 0])
    v_fy1_vector = dir_fy1 * flight_speed
    dir_m1 = (P_FAKE_TARGET - P_M1_START) / np.linalg.norm(P_FAKE_TARGET - P_M1_START)
    v_m1_vector = dir_m1 * V_M1_SPEED
    def get_pos_missile(t): return P_M1_START + v_m1_vector * t
    def get_pos_drone(t): return P_FY1_START + v_fy1_vector * t
    smoke_bombs = [(t_d1, t_f1), (t_d2, t_f2), (t_d3, t_f3)]
    bomb_params = []
    t_impact = np.linalg.norm(P_FAKE_TARGET - P_M1_START) / V_M1_SPEED
    for t_drop, t_fuse in smoke_bombs:
        p_drop = get_pos_drone(t_drop)
        p_detonation = p_drop + v_fy1_vector * t_fuse - np.array([0, 0, 0.5 * G * (t_fuse**2)])
        t_detonation_start = t_drop + t_fuse
        t_smoke_end = t_detonation_start + T_SMOKE_DURATION
        if t_detonation_start < t_impact:
            bomb_params.append((p_detonation, t_detonation_start, min(t_smoke_end, t_impact)))
    if not bomb_params: return 0.0, 0.0
    all_start_times = [p[1] for p in bomb_params]
    all_end_times = [p[2] for p in bomb_params]
    t_sim_start, t_sim_end = min(all_start_times), max(all_end_times)
    dt = 0.01
    total_partial_time, total_complete_time = 0.0, 0.0
    for t in np.arange(t_sim_start, t_sim_end, dt):
        p_missile_now = get_pos_missile(t)
        target_points_now = get_dynamic_silhouette_points(p_missile_now)
        num_total_points = len(target_points_now)
        blocked_points_count = 0
        for target_point in target_points_now:
            is_point_blocked = False
            for p_det, t_det_start, t_smoke_e in bomb_params:
                if not (t >= t_det_start and t < t_smoke_e): continue
                p_smoke_center_now = p_det - np.array([0, 0, V_SINK_SPEED * (t - t_det_start)])
                A, B, P = p_missile_now, target_point, p_smoke_center_now
                AB, AP = B - A, P - A
                len_sq_AB = np.dot(AB, AB)
                if len_sq_AB < 1e-9: continue
                t_proj = np.dot(AP, AB) / len_sq_AB
                if t_proj < 0: dist_sq = np.dot(AP, AP)
                elif t_proj > 1: dist_sq = np.dot(P - B, P - B)
                else: dist_sq = np.dot(AP, AP) - (t_proj**2) * len_sq_AB
                if dist_sq <= R_SMOKE**2:
                    is_point_blocked = True
                    break
            if is_point_blocked: blocked_points_count += 1
        if blocked_points_count > 0: total_partial_time += dt
        if blocked_points_count == num_total_points: total_complete_time += dt
    return total_partial_time, total_complete_time

# --- 3. 主程序：生成最终报告 ---
if __name__ == "__main__":
    # --- ✨ 我们新鲜出炉的、创纪录的冠军策略 (解码后) ---
    q3_champion_strategy = [179.65, 139.66, 0.136, 3.702, 3.765, 5.402, 5.648, 6.036]
    # ----------------------------------------------------

    print("--- 正在为问题三最优策略生成高精度报告 ---")
    start_time = time.time()
    
    # 提取无人机飞行参数
    flight_angle_deg, flight_speed = q3_champion_strategy[0], q3_champion_strategy[1]
    flight_angle_rad = np.deg2rad(flight_angle_deg)
    dir_fy1 = np.array([np.cos(flight_angle_rad), np.sin(flight_angle_rad), 0])
    v_fy1_vector = dir_fy1 * flight_speed
    def get_pos_drone(t): return P_FY1_START + v_fy1_vector * t

    # 准备表格数据
    table_data = []
    bomb_params_list = [q3_champion_strategy[2:4], q3_champion_strategy[4:6], q3_champion_strategy[6:8]]
    
    print("正在分别计算每枚烟幕弹的单独贡献...")
    for t_drop, t_fuse in bomb_params_list:
        p_drop = get_pos_drone(t_drop)
        p_detonation = p_drop + v_fy1_vector * t_fuse - np.array([0, 0, 0.5 * G * (t_fuse**2)])
        
        # 计算单枚弹的贡献 (我们用部分遮蔽时间作为其有效时长)
        individual_partial_time, _ = calculate_single_bomb_time_cylinder([flight_angle_deg, flight_speed, t_drop, t_fuse])
        
        table_data.append({
            "p_drop": p_drop,
            "p_det": p_detonation,
            "duration": individual_partial_time
        })
    
    print("正在计算协同作用下的总遮蔽时间...")
    # 计算总遮蔽时间
    total_partial, total_complete = calculate_total_time_cylinder_dual_q3(q3_champion_strategy)
    
    run_time = time.time() - start_time
    print(f"报告生成完毕, 耗时: {run_time:.2f}s")

    # --- 打印最终报告 ---
    print("\n\n" + "="*165)
    print("问题三：最优策略结果 (高精度动态轮廓模型)")
    print("="*165)
    
    headers = ["无人机运动方向(度)", "无人机运动速度(m/s)", "烟幕弹编号", 
               "投放点x坐标(m)", "投放点y坐标(m)", "投放点z坐标(m)",
               "起爆点x坐标(m)", "起爆点y坐标(m)", "起爆点z坐标(m)", 
               "有效干扰时长(s)"]
    
    print("{:<20} {:<22} {:<12} {:<22} {:<22} {:<22} {:<22} {:<22} {:<22} {:<20}".format(*headers))
    print("-" * 165)

    for i, data in enumerate(table_data):
        if i == 0:
            print("{:<20.2f} {:<22.2f} {:<12} {:<22.2f} {:<22.2f} {:<22.2f} {:<22.2f} {:<22.2f} {:<22.2f} {:<20.4f}".format(
                flight_angle_deg, flight_speed, i + 1,
                data["p_drop"][0], data["p_drop"][1], data["p_drop"][2],
                data["p_det"][0], data["p_det"][1], data["p_det"][2],
                data["duration"]
            ))
        else:
            print("{:<20} {:<22} {:<12} {:<22.2f} {:<22.2f} {:<22.2f} {:<22.2f} {:<22.2f} {:<22.2f} {:<20.4f}".format(
                "", "", i + 1,
                data["p_drop"][0], data["p_drop"][1], data["p_drop"][2],
                data["p_det"][0], data["p_det"][1], data["p_det"][2],
                data["duration"]
            ))
            
    print("-" * 165)
    print(f"注：有效干扰时长为单枚弹药在动态轮廓模型下独立产生的【部分遮蔽】时长。")
    print(f"\n协同作用下总时长: \n  - 总部分遮蔽: {total_partial:.4f} s \n  - 总完全遮蔽: {total_complete:.4f} s")
    print("="*165)