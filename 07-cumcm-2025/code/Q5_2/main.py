# HERA_Defense_System/main.py

import pandas as pd
from datetime import datetime
import config
from utils import WorldModel, DefenseStrategy
from hera_components import StrategicLayer, TacticalLayer, ExecutionLayer, ValidationEngine
from physics_engine import PhysicsEngine

class HERAOrchestrator:
    """Manages the end-to-end planning process using the HERA architecture."""

    def __init__(self):
        self.world_model = WorldModel(
            missiles=config.MISSILES_DATA,
            uavs=config.UAVS_DATA,
            true_target_center=config.TRUE_TARGET_CENTER
        )
        self.physics_engine = PhysicsEngine(self.world_model)
        
        # Initialize layers
        self.strategic_layer = StrategicLayer()
        self.tactical_layer = TacticalLayer()
        # The execution layer needs threat weights, which are determined by the strategic layer
        self.execution_layer = None 
        self.validation_engine = ValidationEngine(self.physics_engine)
        
        self.best_strategy = None
        self.best_score = -1

    def save_strategy_to_excel(self, strategy: DefenseStrategy, score: float, coverage: dict, filename: str):
        """Formats the final strategy and saves it to an Excel file."""
        records = []
        for uav_id, plan in strategy.mission_plans.items():
            for i, action in enumerate(plan.actions):
                uav_start_pos = self.world_model.uavs[uav_id].start_pos
                uav_end_pos_arr = self.physics_engine.get_uav_pos_at_time(
                    uav_id, action.flight_heading, action.flight_velocity, action.release_time
                )
                
                detonation_time = action.release_time + action.fuse_time
                detonation_pos = self.physics_engine.get_cloud_center_at_time(action, detonation_time)

                record = {
                    "无人机编号 (UAV_ID)": uav_id,
                    "烟幕弹序号 (Bomb_No)": i + 1,
                    "目标导弹编号 (Target_Missile_ID)": action.target_missile_id,
                    "无人机飞行速度 (UAV_Speed_m/s)": action.flight_velocity,
                    "无人机航向X (UAV_Heading_X)": action.flight_heading[0],
                    "无人机航向Y (UAV_Heading_Y)": action.flight_heading[1],
                    "烟幕弹投放点X (Release_Pos_X)": uav_end_pos_arr[0],
                    "烟幕弹投放点Y (Release_Pos_Y)": uav_end_pos_arr[1],
                    "烟幕弹投放点Z (Release_Pos_Z)": uav_end_pos_arr[2],
                    "烟幕弹起爆点X (Detonation_Pos_X)": detonation_pos[0],
                    "烟幕弹起爆点Y (Detonation_Pos_Y)": detonation_pos[1],
                    "烟幕弹起爆点Z (Detonation_Pos_Z)": detonation_pos[2],
                }
                records.append(record)
        
        df = pd.DataFrame(records)
        
        # Add summary info
        summary = f"HERA Defense Plan\nTotal Weighted Score: {score:.4f}\nCoverage Details: {coverage}"
        
        with pd.ExcelWriter(filename) as writer:
            # Write an empty df to a sheet to write the summary string
            pd.DataFrame().to_excel(writer, sheet_name='Summary', index=False)
            worksheet = writer.sheets['Summary']
            worksheet.write_string(0, 0, summary)
            df.to_excel(writer, sheet_name='Defense_Plan', index=False)
        
        print(f"\n strategy saved to {filename}")


    def plan_defense(self):
        """Executes the full HERA planning loop."""
        for i in range(config.MAX_REPLANNING_LOOPS):
            print(f"\n--- HERA Planning Cycle {i+1}/{config.MAX_REPLANNING_LOOPS} ---")
            
            # 1. Strategic Layer
            threat_weights = self.strategic_layer.assess_threats(self.world_model)
            assignments = self.strategic_layer.assign_tasks(self.world_model, threat_weights)
            
            # Re-initialize execution layer with current threat assessment
            self.execution_layer = ExecutionLayer(self.physics_engine, threat_weights)
            
            # 2. Tactical Layer
            initial_strategy = self.tactical_layer.coordinate_teams(assignments)

            # 3. Execution Layer
            candidate_strategy = self.execution_layer.create_mission_action_plan(initial_strategy)

            # 4. Validation Engine (with Feedback Loop)
            is_valid, score, coverage = self.validation_engine.validate_plan(candidate_strategy, threat_weights)
            
            if score > self.best_score:
                self.best_score = score
                self.best_strategy = candidate_strategy
            
            if is_valid:
                print("\nPlan approved. Concluding operations.")
                break # Exit the loop if plan is good enough
            
            if i < config.MAX_REPLANNING_LOOPS - 1:
                print("Feedback loop: Restarting planning cycle with refined insights (in a real system).")
        
        print("\n--- HERA Planning Concluded ---")
        if self.best_strategy:
            print(f"Best strategy achieved a score of: {self.best_score:.4f}")
            self.save_strategy_to_excel(
                self.best_strategy, 
                self.best_score, 
                self.physics_engine.simulate_and_evaluate(self.best_strategy, threat_weights)[1],
                "result3.xlsx"
            )
        else:
            print("Could not find a valid defense plan.")


if __name__ == "__main__":
    orchestrator = HERAOrchestrator()
    orchestrator.plan_defense()