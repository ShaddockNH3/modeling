# HERA_Defense_System/physics_engine.py

import numpy as np
import config
from utils import DefenseStrategy, WorldModel

class PhysicsEngine:
    """Handles all physics calculations and evaluates a defense strategy."""

    def __init__(self, world_model: WorldModel):
        self.world_model = world_model
        self.target_pos_arr = world_model.true_target_center.to_array()

    def get_missile_pos_at_time(self, missile_id: str, t: float) -> np.ndarray:
        missile = self.world_model.missiles[missile_id]
        return missile.start_pos.to_array() + missile.velocity_vec * t

    def get_uav_pos_at_time(self, uav_id: str, heading: np.ndarray, speed: float, t: float) -> np.ndarray:
        uav = self.world_model.uavs[uav_id]
        flight_vec = np.append(heading, 0) * speed # Add z=0 for horizontal flight
        return uav.start_pos.to_array() + flight_vec * t

    def get_cloud_center_at_time(self, action, t: float) -> np.ndarray:
        uav = self.world_model.uavs[action.uav_id]
        
        # 1. UAV position at release time
        uav_release_pos = self.get_uav_pos_at_time(
            action.uav_id, action.flight_heading, action.flight_velocity, action.release_time
        )
        
        # 2. Bomb trajectory (parabolic) after release
        detonation_time = action.release_time + action.fuse_time
        time_after_release = detonation_time - action.release_time
        
        bomb_initial_vel = np.append(action.flight_heading, 0) * action.flight_velocity
        
        # s = ut + 0.5at^2
        displacement = bomb_initial_vel * time_after_release + \
                       0.5 * np.array([0, 0, -config.GRAVITY_ACCEL]) * time_after_release**2
        
        detonation_pos = uav_release_pos + displacement

        # 3. Cloud sinking after detonation
        if t < detonation_time or t > detonation_time + config.SMOKE_EFFECTIVE_DURATION:
            return None # Cloud not active

        time_after_detonation = t - detonation_time
        sink_displacement = np.array([0, 0, -config.SMOKE_SINK_SPEED * time_after_detonation])
        
        return detonation_pos + sink_displacement

    def is_line_of_sight_blocked(self, missile_pos: np.ndarray, cloud_center: np.ndarray) -> bool:
        """Checks if a smoke cloud sphere intersects the missile-target line segment."""
        if cloud_center is None:
            return False

        # Vector from missile to target
        ap = self.target_pos_arr - missile_pos
        # Vector from missile to cloud center
        ab = cloud_center - missile_pos
        
        # Project ab onto ap to find the closest point on the line
        proj_length = np.dot(ab, ap) / np.dot(ap, ap)
        
        # Clamp the projection to the line segment [A, P]
        t = np.clip(proj_length, 0, 1)
        
        closest_point_on_segment = missile_pos + t * ap
        distance_sq = np.sum((cloud_center - closest_point_on_segment)**2)
        
        return distance_sq <= config.SMOKE_EFFECTIVE_RADIUS**2

    def simulate_and_evaluate(self, strategy: DefenseStrategy, threat_weights: dict) -> (float, dict):
        """
        Simulates the entire scenario for a given strategy and returns the weighted score.
        """
        total_weighted_score = 0
        coverage_by_missile = {mid: 0 for mid in self.world_model.missiles}
        
        time_grid = np.arange(0, config.SIM_DURATION, config.SIM_TIME_STEP)

        # Pre-calculate all cloud positions over time to speed up the simulation
        all_cloud_trajectories = {}
        for plan in strategy.mission_plans.values():
            for i, action in enumerate(plan.actions):
                key = f"{plan.uav_id}_{i}"
                all_cloud_trajectories[key] = {
                    t: self.get_cloud_center_at_time(action, t) for t in time_grid
                }
        
        for missile_id in self.world_model.missiles.keys():
            is_obscured_at_t = []
            for t in time_grid:
                missile_pos = self.get_missile_pos_at_time(missile_id, t)
                
                # If missile has reached target plane, stop tracking
                if missile_pos[0] <= 0:
                    is_obscured_at_t.append(False)
                    continue

                is_blocked = False
                for key, cloud_traj in all_cloud_trajectories.items():
                    if self.is_line_of_sight_blocked(missile_pos, cloud_traj[t]):
                        is_blocked = True
                        break # One cloud is enough to block
                is_obscured_at_t.append(is_blocked)
            
            # Calculate total time obscured
            missile_coverage_time = np.sum(is_obscured_at_t) * config.SIM_TIME_STEP
            coverage_by_missile[missile_id] = missile_coverage_time
            total_weighted_score += missile_coverage_time * threat_weights.get(missile_id, 1.0)
            
        return total_weighted_score, coverage_by_missile
