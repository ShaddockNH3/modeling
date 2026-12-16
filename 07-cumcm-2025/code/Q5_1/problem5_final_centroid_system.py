# problem5_final_centroid_system.py
# 问题五：基于Q1质心模型的完整三层架构系统
# 使用README中的架构思路，集成optimizers，适配云端快速运行

import numpy as np
import time
import random
# 移除matplotlib相关导入，不需要可视化
from typing import Dict, List, Tuple, Optional
from optimizers_cloud import OptimizationToolbox, IslandGA

# --- 1. 战场参数与质心模型（来自Q1） ---
G = 9.8

# 导弹信息
MISSILE_INFO = {
    0: {"name": "M1", "start_pos": np.array([20000.0, 0.0, 2000.0])},
    1: {"name": "M2", "start_pos": np.array([19000.0, 600.0, 2100.0])},
    2: {"name": "M3", "start_pos": np.array([18000.0, -600.0, 1900.0])}
}
V_MISSILE_SPEED = 300.0

# 无人机信息
UAV_INFO = {
    0: {"name": "FY1", "start_pos": np.array([17800.0, 0.0, 1800.0])},
    1: {"name": "FY2", "start_pos": np.array([12000.0, 1400.0, 1400.0])},
    2: {"name": "FY3", "start_pos": np.array([6000.0, -3000.0, 700.0])},
    3: {"name": "FY4", "start_pos": np.array([11000.0, 2000.0, 1800.0])},
    4: {"name": "FY5", "start_pos": np.array([13000.0, -2000.0, 1300.0])}
}

P_FAKE_TARGET = np.array([0.0, 0.0, 0.0])
R_SMOKE = 10.0
V_SINK_SPEED = 3.0
T_SMOKE_DURATION = 20.0

# 质心模型参数（来自Q1）
R_CYLINDER = 7.0
H_CYLINDER = 10.0
P_CYLINDER_BASE_CENTER = np.array([0.0, 200.0, 0.0])
P_TRUE_TARGET_CENTER = P_CYLINDER_BASE_CENTER + np.array([0, 0, H_CYLINDER / 2])  # 质心

# --- 2. 质心模型核心评估函数 ---

def calculate_shielding_time_centroid(assignment_strategy: Dict[int, List[Tuple[int, List[float]]]], 
                                    use_threat_weighting: bool = True) -> float:
    """基于Q1质心模型的遮蔽时间计算"""
    if not assignment_strategy:
        return 0.0
    
    # 计算威胁权重
    strategic_layer = StrategicLayer()
    missile_threats = {}
    for missile_id in MISSILE_INFO:
        if use_threat_weighting:
            threat_index = strategic_layer.calculate_threat_index(missile_id)
            missile_threats[missile_id] = threat_index / 100.0
        else:
            missile_threats[missile_id] = 1.0
    
    total_weighted_effect = 0.0
    
    # 计算每个导弹的遮蔽时间
    for missile_id, uav_strategies in assignment_strategy.items():
        if not uav_strategies:
            continue
            
        missile_start = MISSILE_INFO[missile_id]["start_pos"]
        dir_missile = (P_FAKE_TARGET - missile_start) / np.linalg.norm(P_FAKE_TARGET - missile_start)
        v_missile_vector = dir_missile * V_MISSILE_SPEED
        t_impact = np.linalg.norm(P_FAKE_TARGET - missile_start) / V_MISSILE_SPEED
        
        # 收集烟幕信息
        bomb_params = []
        for uav_id, strategy in uav_strategies:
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
                bomb_params.append((p_detonation, t_det_start, min(t_smoke_end, t_impact)))
        
        if not bomb_params:
            continue
            
        # 使用质心模型计算遮蔽时间
        missile_shielding_time = 0.0
        t_start = min(p[1] for p in bomb_params)
        t_end = max(p[2] for p in bomb_params)
        dt = 0.1  # 质心模型使用较大时间步长
        
        for t in np.arange(t_start, t_end, dt):
            if t >= t_impact:
                break
                
            p_missile_now = missile_start + v_missile_vector * t
            is_blocked = False
            
            for p_det, t_det_start, t_smoke_e in bomb_params:
                if t_det_start <= t < t_smoke_e:
                    p_smoke_center_now = p_det - np.array([0, 0, V_SINK_SPEED * (t - t_det_start)])
                    if is_missile_blocked_centroid(p_missile_now, p_smoke_center_now):
                        is_blocked = True
                        break
            
            if is_blocked:
                missile_shielding_time += dt
        
        # 应用威胁权重
        weighted_effect = missile_shielding_time * missile_threats[missile_id]
        total_weighted_effect += weighted_effect
    
    return total_weighted_effect

def is_missile_blocked_centroid(missile_pos: np.ndarray, smoke_center: np.ndarray) -> bool:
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

# --- 3. 第一层：战略层 - 威胁评估与任务分配 ---

class StrategicLayer:
    """战略层：基于威胁评估的智能任务分配（README架构）"""
    
    def __init__(self):
        self.missiles = list(MISSILE_INFO.keys())
        self.uavs = list(UAV_INFO.keys())
        
    def calculate_threat_index(self, missile_id: int, current_time: float = 0.0) -> float:
        """威胁指数计算（基于README中的威胁评估模型）"""
        missile_start = MISSILE_INFO[missile_id]["start_pos"]
        
        # 计算物理指标
        total_flight_time = np.linalg.norm(P_FAKE_TARGET - missile_start) / V_MISSILE_SPEED
        remaining_time = max(0.1, total_flight_time - current_time)
        
        # 距离威胁：导弹轨迹与真目标质心的最近距离
        dir_missile = (P_FAKE_TARGET - missile_start) / np.linalg.norm(P_FAKE_TARGET - missile_start)
        to_target = P_TRUE_TARGET_CENTER - missile_start
        proj_length = np.dot(to_target, dir_missile)
        closest_point = missile_start + proj_length * dir_missile
        min_distance = np.linalg.norm(closest_point - P_TRUE_TARGET_CENTER)
        
        # 可拦截性评估
        intercept_point = missile_start + 0.3 * (P_FAKE_TARGET - missile_start)
        min_uav_distance = float('inf')
        for uav_id in self.uavs:
            uav_pos = UAV_INFO[uav_id]["start_pos"]
            distance = np.linalg.norm(intercept_point - uav_pos)
            min_uav_distance = min(min_uav_distance, distance)
        
        # 归一化评分
        time_score = np.clip(100.0 * (1.0 - remaining_time / 70.0), 0, 100)
        distance_score = np.clip(100.0 * (1.0 - min_distance / 5000.0), 0, 100)
        interceptability_score = np.clip(100.0 * (1.0 - min_uav_distance / 15000.0), 0, 100)
        
        # 威胁加权求和
        total_threat = (time_score * 0.5 + distance_score * 0.3 + interceptability_score * 0.2)
        return total_threat
    
    def auction_based_assignment(self, threat_threshold_high: float = 80, 
                               threat_threshold_medium: float = 50) -> Dict[int, List[int]]:
        """基于拍卖机制的任务分配（README架构思路）"""
        print("=== 第一层：战略层 - 威胁评估与拍卖分配 ===")
        
        # 计算所有导弹的威胁指数
        missile_threats = {}
        for missile_id in self.missiles:
            threat = self.calculate_threat_index(missile_id)
            missile_threats[missile_id] = threat
            
            # 威胁等级分类
            if threat >= threat_threshold_high:
                level = "🔴 极高威胁"
            elif threat >= threat_threshold_medium:
                level = "🟠 高威胁"
            else:
                level = "🟡 中威胁"
            
            print(f"  {MISSILE_INFO[missile_id]['name']}: {threat:.1f}分 ({level})")
        
        # 按威胁指数排序分配
        sorted_missiles = sorted(self.missiles, key=lambda m: missile_threats[m], reverse=True)
        assignment = {missile_id: [] for missile_id in self.missiles}
        available_uavs = list(self.uavs)
        
        print(f"\n🎯 威胁优先级分配:")
        for missile_id in sorted_missiles:
            threat_level = missile_threats[missile_id]
            
            # 根据威胁级别分配无人机数量
            if threat_level >= threat_threshold_high:
                target_uav_count = 2  # 高威胁：2架
            elif threat_level >= threat_threshold_medium:
                target_uav_count = 2  # 中威胁：2架
            else:
                target_uav_count = 1  # 低威胁：1架
            
            # 分配成本最低的无人机
            assigned_count = 0
            uav_costs = [(uav_id, self._calculate_assignment_cost(uav_id, missile_id)) 
                        for uav_id in available_uavs]
            uav_costs.sort(key=lambda x: x[1])
            
            for uav_id, cost in uav_costs:
                if assigned_count >= target_uav_count:
                    break
                assignment[missile_id].append(uav_id)
                available_uavs.remove(uav_id)
                assigned_count += 1
                print(f"    {UAV_INFO[uav_id]['name']} → {MISSILE_INFO[missile_id]['name']} (成本: {cost:.2f})")
        
        # 处理剩余无人机
        for uav_id in available_uavs:
            # 分配给威胁最高的导弹
            best_missile = sorted_missiles[0]
            assignment[best_missile].append(uav_id)
            print(f"    剩余 {UAV_INFO[uav_id]['name']} → {MISSILE_INFO[best_missile]['name']}")
        
        return assignment
    
    def _calculate_assignment_cost(self, uav_id: int, missile_id: int) -> float:
        """计算分配成本"""
        uav_pos = UAV_INFO[uav_id]["start_pos"]
        missile_start = MISSILE_INFO[missile_id]["start_pos"]
        intercept_point = missile_start + 0.3 * (P_FAKE_TARGET - missile_start)
        return np.linalg.norm(intercept_point - uav_pos) / 1000.0

# --- 4. 第二层：战术层 - 协同进化优化 ---

class TacticalLayer:
    """战术层：基于协同进化的团队配合优化（README架构）"""
    
    def __init__(self):
        self.toolbox = OptimizationToolbox()
        
    def optimize_team_cooperation(self, missile_id: int, uav_team: List[int]) -> List[Tuple[int, List[float]]]:
        """团队协同优化（使用README中的协同进化思路）"""
        team_names = [UAV_INFO[u]['name'] for u in uav_team]
        print(f"\n=== 第二层：战术层 - 团队协同优化 ===")
        print(f"目标导弹: {MISSILE_INFO[missile_id]['name']}, 团队: {team_names}")
        
        if len(uav_team) == 1:
            # 单机任务，调用执行层
            print(f"  🚁 单机模式，调用执行层优化器")
            execution_layer = ExecutionLayer()
            strategy = execution_layer.single_uav_optimization(missile_id, uav_team[0])
            return [(uav_team[0], strategy)]
        else:
            # 多机协同，使用岛屿模型GA（Q4核心算法）
            print(f"  🤝 多机协同模式，启动岛屿模型GA")
            island_ga = IslandGA(missile_id, uav_team)
            result = island_ga.optimize()
            return result

# --- 5. 第三层：执行层 - 单机精确优化 ---

class ExecutionLayer:
    """执行层：单机精确战术规划（README架构）"""
    
    def __init__(self):
        self.toolbox = OptimizationToolbox()
        
    def single_uav_optimization(self, missile_id: int, uav_id: int) -> List[float]:
        """单无人机精确优化（调用optimizers工具箱）"""
        print(f"    ⚙️  执行层：{UAV_INFO[uav_id]['name']} vs {MISSILE_INFO[missile_id]['name']}")
        
        # 调用优化器工具箱的最强算法
        optimal_strategy, optimal_effect = self.toolbox.solve_single_uav_single_missile(
            missile_id=missile_id,
            uav_id=uav_id,
            method="auto",     # 自动选择最佳方法
            pop_size=200,      # 增大种群规模
            generations=500    # 增加迭代数
        )
        
        print(f"    ✅ 执行层优化完成，效果: {optimal_effect:.4f}s")
        return optimal_strategy

# --- 6. 多层架构集成系统 ---

class CentroidMultiLayerSystem:
    """基于质心模型的三层架构系统（完整README架构实现）"""
    
    def __init__(self):
        self.strategic_layer = StrategicLayer()
        self.tactical_layer = TacticalLayer()
        self.execution_layer = ExecutionLayer()
        
    def solve_problem5_complete(self) -> Dict[int, List[Tuple[int, List[float]]]]:
        """完整解决问题5（README完整架构流程）"""
        print("="*80)
        print("问题五：基于Q1质心模型的三层架构完整系统")
        print("战略层→战术层→执行层 完整流程")
        print("="*80)
        
        start_time = time.time()
        
        # 第一层：战略层 - 威胁评估与任务分配
        print("\n🎯 第一层：战略层分析...")
        missile_assignment = self.strategic_layer.auction_based_assignment()
        
        # 第二层+第三层：战术协同+执行优化
        final_strategy = {}
        
        for missile_id, uav_team in missile_assignment.items():
            if not uav_team:
                continue
                
            print(f"\n🚀 处理导弹 {MISSILE_INFO[missile_id]['name']}...")
            
            # 第二层：战术层协同优化
            team_strategies = self.tactical_layer.optimize_team_cooperation(missile_id, uav_team)
            final_strategy[missile_id] = team_strategies
        
        optimization_time = time.time() - start_time
        
        # 计算最终效果
        total_effect = calculate_shielding_time_centroid(final_strategy, use_threat_weighting=True)
        simple_effect = calculate_shielding_time_centroid(final_strategy, use_threat_weighting=False)
        
        print(f"\n" + "="*80)
        print(f"🎉 三层架构优化完成！")
        print(f"⏱️  总优化时间: {optimization_time:.2f}s")
        print(f"🎯 威胁加权效益: {total_effect:.4f}")
        print(f"📊 简单求和效益: {simple_effect:.4f}")
        print(f"💡 智能化提升: {((total_effect-simple_effect)/simple_effect)*100:.2f}%")
        print(f"🔬 使用模型: Q1质心模型")
        print("="*80)
        
        return final_strategy

# --- 7. 文字结果输出模块 ---

def print_detailed_results(strategy: Dict[int, List[Tuple[int, List[float]]]]) -> None:
    """打印详细的文字结果表格"""
    
    print("\n\n" + "="*120)
    print("问题五：最优策略详细结果")
    print("="*120)
    
    headers = ["导弹编号", "无人机编号", "飞行角度(度)", "飞行速度(m/s)", 
               "投放时间(s)", "引信时间(s)", "投放点坐标", "起爆点坐标", "遮蔽时长(s)"]
    
    print("{:<10} {:<12} {:<12} {:<15} {:<12} {:<12} {:<25} {:<25} {:<12}".format(*headers))
    print("-" * 120)

    total_individual_time = 0.0
    
    for missile_id, uav_strategies in strategy.items():
        missile_name = MISSILE_INFO[missile_id]["name"]
        
        for uav_id, uav_strategy in uav_strategies:
            uav_name = UAV_INFO[uav_id]["name"]
            
            # 解析策略参数
            if len(uav_strategy) >= 4:
                angle, speed, t_drop, t_fuse = uav_strategy[:4]
                
                # 计算投放点和起爆点
                uav_start_pos = UAV_INFO[uav_id]["start_pos"]
                angle_rad = np.deg2rad(angle)
                dir_uav = np.array([np.cos(angle_rad), np.sin(angle_rad), 0])
                v_uav_vector = dir_uav * speed
                
                p_drop = uav_start_pos + v_uav_vector * t_drop
                p_detonation = p_drop + v_uav_vector * t_fuse - np.array([0, 0, 0.5 * G * (t_fuse**2)])
                
                # 计算单独有效时长
                individual_assignment = {missile_id: [(uav_id, uav_strategy)]}
                individual_time = calculate_shielding_time_centroid(individual_assignment)
                total_individual_time += individual_time
                
                # 格式化坐标
                drop_coord = f"({p_drop[0]:.1f},{p_drop[1]:.1f},{p_drop[2]:.1f})"
                det_coord = f"({p_detonation[0]:.1f},{p_detonation[1]:.1f},{p_detonation[2]:.1f})"
                
                print("{:<10} {:<12} {:<12.2f} {:<15.2f} {:<12.2f} {:<12.2f} {:<25} {:<25} {:<12.4f}".format(
                    missile_name, uav_name, angle, speed, t_drop, t_fuse,
                    drop_coord, det_coord, individual_time
                ))
    
    print("-" * 120)
    
    # 计算协同作用下的总时长
    total_cooperative_time = calculate_shielding_time_centroid(strategy)
    
    print(f"\n效果分析:")
    print(f"  - 各无人机独立时长之和: {total_individual_time:.4f} s")
    print(f"  - 协同作用下总遮蔽时长: {total_cooperative_time:.4f} s")
    print(f"  - 协同增益: {total_cooperative_time - total_individual_time:.4f} s")
    print("="*120)

# --- 8. 主程序 ---

def main():
    """主程序：完整运行问题五解决方案"""
    print("="*100)
    print("问题五：基于Q1质心模型的三层架构系统")
    print("集成optimizers工具箱，生成图片格式综合报告")
    print("="*100)
    
    # 设置随机种子
    random.seed(42)
    np.random.seed(42)
    
    # 创建系统
    system = CentroidMultiLayerSystem()
    
    # 运行完整求解
    start_time = time.time()
    optimal_strategy = system.solve_problem5_complete()
    total_time = time.time() - start_time
    
    # 计算系统统计
    total_effect = calculate_shielding_time_centroid(optimal_strategy, use_threat_weighting=True)
    simple_effect = calculate_shielding_time_centroid(optimal_strategy, use_threat_weighting=False)
    
    system_stats = {
        'total_time': total_time,
        'total_effect': total_effect,
        'simple_effect': simple_effect,
        'improvement': ((total_effect - simple_effect) / simple_effect) * 100 if simple_effect > 0 else 0
    }
    
    # 输出详细结果表格
    print_detailed_results(optimal_strategy)
    
    # 输出系统总结
    print(f"\n" + "="*100)
    print(f"📊 最终系统性能报告")
    print(f"="*100)
    print(f"⏱️  总运行时间: {total_time:.2f}s")
    print(f"🎯 威胁加权效益: {total_effect:.4f}")
    print(f"📊 简单求和效益: {simple_effect:.4f}")
    print(f"💡 智能化提升: {system_stats['improvement']:.2f}%")
    print(f"🔬 技术特点: Q1质心模型 + README三层架构 + optimizers工具箱")
    print(f"📈 参数设置: 种群200, 迭代500代, 高精度优化")
    
    # 详细策略输出
    print(f"\n📋 详细策略参数:")
    for missile_id, uav_strategies in optimal_strategy.items():
        print(f"\n导弹 {MISSILE_INFO[missile_id]['name']}:")
        for uav_id, strategy in uav_strategies:
            angle, speed, t_drop, t_fuse = strategy
            print(f"  {UAV_INFO[uav_id]['name']}: 角度{angle:.1f}°, 速度{speed:.1f}m/s, "
                  f"投放{t_drop:.2f}s, 引信{t_fuse:.2f}s")
    
    print(f"\n🎉 问题五完整解决方案已生成！")
    print("="*100)
    
    return optimal_strategy

if __name__ == "__main__":
    main()
