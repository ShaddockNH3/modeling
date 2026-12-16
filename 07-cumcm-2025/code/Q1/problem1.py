# problem1.py
# 问题一：固定策略下的有效遮蔽时长计算

import numpy as np

# --- 1. 初始化战场参数 ---
# 使用numpy数组进行向量化计算，效率更高

# a. 物理与环境常量
G = 9.8  # 重力加速度 (m/s^2)

# b. 导弹 M1 参数
P_M1_START = np.array([20000.0, 0.0, 2000.0])      # M1起始位置
V_M1_SPEED = 300.0                                 # M1飞行速度

# c. 无人机 FY1 参数
P_FY1_START = np.array([17800.0, 0.0, 1800.0])     # FY1起始位置
V_FY1_SPEED = 120.0                                # FY1飞行速度

# d. 目标参数
P_FAKE_TARGET = np.array([0.0, 0.0, 0.0])           # 假目标位置 (原点)
# 真目标圆柱底面圆心(0,200,0), 半径7, 高10. 我们采用线模型, 取其中心点
P_TRUE_TARGET_CENTER = np.array([0.0, 200.0, 5.0]) 

# e. 烟幕弹与烟幕云参数
R_SMOKE = 10.0                                     # 烟幕云半径
V_SINK_SPEED = 3.0                                 # 烟幕云下沉速度
T_SMOKE_DURATION = 20.0                            # 烟幕有效持续时间

# f. 问题一给定的策略参数
T_DROP = 1.5                                       # 任务开始后1.5s投放
T_FUSE = 3.6                                       # 弹体投放后3.6s引信起爆

# --- 2. 运动轨迹建模 ---

# a. 计算M1和FY1的飞行向量 (方向 * 速度)
# 首先计算单位方向向量, 再乘以速度
dir_m1 = (P_FAKE_TARGET - P_M1_START) / np.linalg.norm(P_FAKE_TARGET - P_M1_START)
V_M1_VECTOR = dir_m1 * V_M1_SPEED

# 定义一个无人机在自己飞行高度上的目标点 (XY坐标与假目标相同)
p_fy1_target_proj = np.array([P_FAKE_TARGET[0], P_FAKE_TARGET[1], P_FY1_START[2]])

# 基于这个水平目标点计算方向, 确保Z方向分量为0
dir_fy1 = (p_fy1_target_proj - P_FY1_START) / np.linalg.norm(p_fy1_target_proj - P_FY1_START)
V_FY1_VECTOR = dir_fy1 * V_FY1_SPEED

# b. 定义函数, 用于计算任意时刻 t 的位置
def get_pos_missile(t):
    # 计算t时刻的导弹位置
    return P_M1_START + V_M1_VECTOR * t

def get_pos_drone(t):
    # 计算t时刻的无人机位置
    return P_FY1_START + V_FY1_VECTOR * t

# --- 3. 计算烟幕弹关键节点 ---

# a. 投放点: 无人机在 T_DROP 时刻的位置
p_drop = get_pos_drone(T_DROP)

# b. 引爆点: 烟幕弹从投放点开始, 做平抛运动, 经过 T_FUSE 时间后的位置
# 水平位移 = 投放点的水平位置 + 无人机水平速度 * 引信时间
# 垂直位移 = 投放点的高度 - 0.5 * g * t^2
p_detonation = np.array([
    p_drop[0] + V_FY1_VECTOR[0] * T_FUSE,
    p_drop[1] + V_FY1_VECTOR[1] * T_FUSE,
    p_drop[2] - 0.5 * G * (T_FUSE**2)
])

# c. 烟幕云生命周期
t_detonation_start = T_DROP + T_FUSE
t_smoke_end = t_detonation_start + T_SMOKE_DURATION

# --- 4. 离散化仿真与遮蔽判断 ---

# a. 设置仿真参数
dt = 0.001  # 时间步长, 0.001s精度
total_effective_time = 0.0

# 导弹击中假目标的时间
t_impact = np.linalg.norm(P_FAKE_TARGET - P_M1_START) / V_M1_SPEED

# 仿真时间从烟幕云诞生开始, 到烟幕云失效或导弹击中目标时结束(取较早者)
t_sim_start = t_detonation_start
t_sim_end = min(t_smoke_end, t_impact)

# b. 开始时间步进循环
for t in np.arange(t_sim_start, t_sim_end, dt):
    # i. 获取当前时刻, 导弹和烟幕云的位置
    p_missile_now = get_pos_missile(t)
    
    time_since_detonation = t - t_detonation_start
    p_smoke_center_now = p_detonation - np.array([0, 0, V_SINK_SPEED * time_since_detonation])
    
    # ii. 遮蔽判断 (核心几何问题)
    # 判断 烟幕球体 是否与 导弹-真目标中心点 连线相交
    # 等价于判断 烟幕中心点 到 该线段的距离 是否小于等于 烟幕半径
    
    # 定义线段的起点A, 终点B, 和球心P
    A = p_missile_now
    B = P_TRUE_TARGET_CENTER
    P = p_smoke_center_now
    
    # 计算方向向量和相关向量
    AB = B - A
    AP = P - A
    
    # 计算P点在线AB上的投影位置 (用参数t_proj表示)
    len_sq_AB = np.dot(AB, AB)
    if len_sq_AB == 0: continue # 避免除以0, 导弹恰好在目标点
    
    t_proj = np.dot(AP, AB) / len_sq_AB
    
    # 判断投影点是否在线段AB内, 并计算球心P到线段的最短距离
    if t_proj < 0:
        # 投影在线段A点外侧, 最短距离是 P到A的距离
        dist_sq = np.dot(AP, AP)
    elif t_proj > 1:
        # 投影在线段B点外侧, 最短距离是 P到B的距离
        BP = P - B
        dist_sq = np.dot(BP, BP)
    else:
        # 投影在线段AB内部, 计算点到直线的距离 (勾股定理)
        dist_sq = np.dot(AP, AP) - (t_proj**2) * len_sq_AB
        
    # iii. 如果距离的平方 <= 半径的平方, 则视为有效遮蔽
    if dist_sq <= R_SMOKE**2:
        total_effective_time += dt

# --- 5. 输出结果 ---
print("--- 问题一计算结果 ---")
print(f"无人机投放点坐标: ({p_drop[0]:.2f}, {p_drop[1]:.2f}, {p_drop[2]:.2f})")
print(f"烟幕弹引爆点坐标: ({p_detonation[0]:.2f}, {p_detonation[1]:.2f}, {p_detonation[2]:.2f})")
print(f"烟幕云生效时间窗口: [{t_detonation_start:.2f}s, {t_sim_end:.2f}s]")
print(f"导弹预计击中时间: {t_impact:.2f}s")
print("--------------------")
print(f"最终有效遮蔽时长: {total_effective_time:.4f} s")