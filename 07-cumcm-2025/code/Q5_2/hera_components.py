# HERA_Defense_System/hera_components.py

import numpy as np
import random
from typing import Dict, List
import config
from utils import WorldModel, DefenseStrategy, UAVMissionPlan, BombDropAction
from physics_engine import PhysicsEngine

class StrategicLayer:
    """HERA-S: Assesses threats and assigns high-level tasks."""
    def assess_threats(self, world_model: WorldModel) -> Dict[str, float]:
        """Calculates a threat weight for each missile.
        A simple model: closer missiles are more dangerous."""
        threats = {}
        positions = np.array([m.start_pos.to_array() for m in world_model.missiles.values()])
        distances = np.linalg.norm(positions, axis=1)
        
        # Normalize threat weights (higher weight for closer missiles)
        inv_distances = 1 / distances
        threat_weights = inv_distances / np.sum(inv_distances)
        
        for i, missile_id in enumerate(world_model.missiles.keys()):
            threats[missile_id] = threat_weights[i]
            
        print(f"Strategic Layer: Threat assessment complete. Weights: {threats}")
        return threats

    def assign_tasks(self, world_model: WorldModel, threat_weights: Dict[str, float]) -> Dict[str, List[str]]:
        """Assigns UAVs to missiles based on threats.
        Simple heuristic: assign UAVs to the highest threat they can reasonably engage."""
        
        # For this problem, all UAVs are tasked to engage all missiles.
        # A more complex scenario might involve range limits or specialization.
        assignments = {missile_id: list(world_model.uavs.keys()) for missile_id in world_model.missiles}
        
        print("Strategic Layer: All UAVs assigned to engage all threats.")
        return assignments

class TacticalLayer:
    """HERA-T: Coordinates team actions for synergy."""
    def coordinate_teams(self, assignments: Dict[str, List[str]]) -> DefenseStrategy:
        """
        Takes strategic assignments and creates an initial, unoptimized DefenseStrategy.
        This layer's job is to deconflict and sequence. Here, we create placeholders.
        The real optimization happens in the Execution Layer.
        """
        strategy = DefenseStrategy()
        # Allocate one bomb drop action per UAV for now as a starting point
        # A smarter layer would allocate based on marginal utility
        for missile_id, uav_ids in assignments.items():
            for uav_id in uav_ids:
                if uav_id not in strategy.mission_plans:
                    strategy.mission_plans[uav_id] = UAVMissionPlan(uav_id=uav_id)
                
                # Create a placeholder action. The Execution Layer will optimize its parameters.
                # Here, we only assign the target.
                action = BombDropAction(
                    uav_id=uav_id,
                    target_missile_id=missile_id,
                    flight_velocity=0, # to be optimized
                    flight_heading=np.array([0,0]), # to be optimized
                    release_time=0, # to be optimized
                    fuse_time=0, # to be optimized
                )
                # For simplicity, each UAV drops 1 bomb per missile. Max 3 bombs total.
                if len(strategy.mission_plans[uav_id].actions) < 3:
                     strategy.mission_plans[uav_id].actions.append(action)

        print("Tactical Layer: Initial placeholders for defense strategy created.")
        return strategy

class ExecutionLayer:
    """HERA-E: Optimizes the detailed actions for each individual UAV."""

    def __init__(self, physics_engine: PhysicsEngine, threat_weights: Dict[str, float]):
        self.physics_engine = physics_engine
        self.threat_weights = threat_weights

    def _generate_random_action(self, base_action: BombDropAction, prev_release_time: float) -> BombDropAction:
        """Generates a single randomized (but valid) action."""
        # Random flight vector
        angle = random.uniform(0, 2 * np.pi)
        heading = np.array([np.cos(angle), np.sin(angle)])
        speed = random.uniform(config.UAV_MIN_SPEED, config.UAV_MAX_SPEED)
        
        # Random timing, respecting the 1s interval
        release_time = random.uniform(prev_release_time + config.BOMB_DROP_INTERVAL, 30.0)
        fuse_time = random.uniform(1.0, 8.0)
        
        return BombDropAction(
            uav_id=base_action.uav_id,
            target_missile_id=base_action.target_missile_id,
            flight_velocity=speed,
            flight_heading=heading,
            release_time=release_time,
            fuse_time=fuse_time,
        )

    def optimize_uav_plan(self, plan: UAVMissionPlan) -> UAVMissionPlan:
        """
        Uses a simple randomized search (as a stand-in for a GA) to find a good plan.
        """
        best_plan = None
        best_score = -1
        
        # This is a simplified Monte Carlo search. A real GA would have crossover, mutation etc.
        num_iterations = 200 # Higher gives better results but is slower
        for _ in range(num_iterations):
            current_plan = UAVMissionPlan(uav_id=plan.uav_id)
            last_release_time = -1.0
            
            # Generate a sequence of random but valid actions
            for action_template in plan.actions:
                new_action = self._generate_random_action(action_template, last_release_time)
                current_plan.actions.append(new_action)
                last_release_time = new_action.release_time

            # Evaluate this single UAV's plan
            temp_strategy = DefenseStrategy(mission_plans={plan.uav_id: current_plan})
            score, _ = self.physics_engine.simulate_and_evaluate(temp_strategy, self.threat_weights)

            if score > best_score:
                best_score = score
                best_plan = current_plan
        
        print(f"Execution Layer: Optimized plan for {plan.uav_id}. Best local score: {best_score:.2f}")
        return best_plan if best_plan else plan

    def create_mission_action_plan(self, strategy: DefenseStrategy) -> DefenseStrategy:
        """Optimizes the full defense strategy, one UAV at a time."""
        optimized_strategy = DefenseStrategy()
        for uav_id, plan in strategy.mission_plans.items():
            optimized_plan = self.optimize_uav_plan(plan)
            optimized_strategy.mission_plans[uav_id] = optimized_plan
        return optimized_strategy

class ValidationEngine:
    """Simulates the final plan to validate its effectiveness."""
    def __init__(self, physics_engine: PhysicsEngine):
        self.physics_engine = physics_engine

    def validate_plan(self, strategy: DefenseStrategy, threat_weights: dict) -> (bool, float, dict):
        print("\nValidation Engine: Running full simulation on candidate plan...")
        score, coverage_details = self.physics_engine.simulate_and_evaluate(strategy, threat_weights)
        
        is_valid = score >= config.VALIDATION_SUCCESS_THRESHOLD
        
        print(f"Validation Engine:  Score = {score:.2f}")
        print(f"Validation Engine: Coverage Details = {coverage_details}")
        if is_valid:
            print(f"Validation Engine: Plan PASSED (Score >= {config.VALIDATION_SUCCESS_THRESHOLD})")
        else:
            print(f"Validation Engine: Plan FAILED (Score < {config.VALIDATION_SUCCESS_THRESHOLD}). Triggering replan.")
            
        return is_valid, score, coverage_details