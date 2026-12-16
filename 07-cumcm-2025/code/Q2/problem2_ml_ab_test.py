# problem2_ml_ab_test.py
# 问题二：对机器学习方案进行严格的A/B对比测试

import numpy as np
import time
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# --- 1. 核心物理仿真函数 ---
G = 9.8
P_M1_START = np.array([20000.0, 0.0, 2000.0])
V_M1_SPEED = 300.0
P_FY1_START = np.array([17800.0, 0.0, 1800.0])
P_FAKE_TARGET = np.array([0.0, 0.0, 0.0])
P_TRUE_TARGET_CENTER = np.array([0.0, 200.0, 5.0])
R_SMOKE = 10.0
V_SINK_SPEED = 3.0
T_SMOKE_DURATION = 20.0

def calculate_obscuration_time(strategy):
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
        if len_sq_AB == 0: continue
        t_proj = np.dot(AP, AB) / len_sq_AB
        if t_proj < 0: dist_sq = np.dot(AP, AP)
        elif t_proj > 1: dist_sq = np.dot(P - B, P - B)
        else: dist_sq = np.dot(AP, AP) - (t_proj**2) * len_sq_AB
        if dist_sq <= R_SMOKE**2:
            total_effective_time += dt
    return total_effective_time

# --- 2. 将完整的ML实验流程封装成一个函数 ---
def run_ml_experiment(seed_strategy, seed_name, num_samples=2000, num_candidates=1000000):
    """
    执行一次完整的、基于特定种子的机器学习采样、训练和验证流程
    """
    print(f"\n\n===== 开始实验: 基于 [{seed_name}] 的智能采样 =====")
    
    # 步骤A: 智能生成训练数据
    print(f"开始智能生成 {num_samples} 份训练数据...")
    print(f"采样中心 (种子解): {[f'{s:.2f}' for s in seed_strategy]}")
    start_time = time.time()
    bounds = np.array([(175, 185), (70, 140), (0.1, 50), (0.1, 20)])
    X_data, y_data = [], []
    perturbation_std = np.array([1.0, 5.0, 1.0, 0.5])
    for _ in range(num_samples):
        noise = np.random.normal(0, perturbation_std)
        new_strategy = seed_strategy + noise
        new_strategy = np.clip(new_strategy, bounds[:, 0], bounds[:, 1])
        result_time = calculate_obscuration_time(new_strategy)
        X_data.append(new_strategy)
        y_data.append(result_time)
    run_time = time.time() - start_time
    print(f"数据生成完毕, 耗时: {run_time:.2f} s")
    non_zero_count = np.sum(np.array(y_data) > 0)
    print(f"数据集中, 结果大于0的样本有: {non_zero_count} 个，占比: {non_zero_count/num_samples:.2%}")
    
    # 步骤B: 训练模型
    print("\n开始训练机器学习模型...")
    if non_zero_count == 0:
        print("警告: 训练数据全为0, 模型无法学到任何信息。实验提前结束。")
        return
    X_train, X_test, y_train, y_test = train_test_split(np.array(X_data), np.array(y_data), test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    print(f"模型训练完毕。在测试集上的均方误差(MSE): {mse:.4f}")
    
    # 步骤C: 使用模型进行“伪优化”
    print(f"\n开始使用模型从 {num_candidates} 个候选策略中寻找“最优解”...")
    candidate_strategies = np.random.rand(num_candidates, 4) * (bounds[:, 1] - bounds[:, 0]) + bounds[:, 0]
    predicted_times = model.predict(candidate_strategies)
    best_index = np.argmax(predicted_times)
    ml_best_strategy = candidate_strategies[best_index]
    ml_predicted_time = predicted_times[best_index]
    
    # 步骤D: 验证模型找到的解
    print("\n开始验证模型找到的'最优策略'的真实效果...")
    actual_time = calculate_obscuration_time(ml_best_strategy)
    
    # 步骤E: 打印本次实验的总结
    print(f"\n--- [{seed_name}] 实验结果 ---")
    print(f"ML模型预测的最优时长: {ml_predicted_time:.4f} s (模型自己的想象)")
    print(f"ML策略的真实遮蔽时长: {actual_time:.4f} s (残酷的现实)")
    print("--- ML模型找到的策略详情 ---")
    print(f"  - 飞行角度: {ml_best_strategy[0]:.2f} 度")
    print(f"  - 飞行速度: {ml_best_strategy[1]:.2f} m/s")
    print(f"  - 投放时间: {ml_best_strategy[2]:.2f} s")
    print(f"  - 引信时间: {ml_best_strategy[3]:.2f} s")
    print("="*50)


# --- 3. 执行A/B对比测试 ---
if __name__ == "__main__":
    # 定义两份种子
    seed_brute_force = np.array([177.5, 80.0, 1.0, 3.0])  # 暴力搜索的结果 (~3.21s)
    seed_ga = np.array([177.71, 80.34, 0.16, 2.68])      # GA的结果 (~4.72s)
    
    # 执行实验A
    run_ml_experiment(seed_brute_force, "暴力搜索种子")
    
    # 执行实验B
    run_ml_experiment(seed_ga, "遗传算法种子")
    