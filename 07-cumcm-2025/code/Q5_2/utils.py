# HERA_Defense_System/utils.py

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict

# Using a simple class for 3D vectors for clarity
@dataclass
class Vector3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def to_array(self):
        return np.array([self.x, self.y, self.z])

    @staticmethod
    def from_array(arr):
        return Vector3(arr[0], arr[1], arr[2])

# Data structures for the simulation entities
@dataclass
class Missile:
    id: str
    start_pos: Vector3
    velocity_vec: np.ndarray = field(init=False)

    def __post_init__(self):
        # Missiles fly towards the fake target at (0,0,0)
        start_pos_arr = self.start_pos.to_array()
        direction = -start_pos_arr / np.linalg.norm(start_pos_arr)
        self.velocity_vec = 300.0 * direction

@dataclass
class UAV:
    id: str
    start_pos: Vector3

# Defines a single action for a single smoke bomb
@dataclass
class BombDropAction:
    uav_id: str
    target_missile_id: str
    flight_velocity: float # Speed between 70-140 m/s
    flight_heading: np.ndarray # 2D unit vector for direction
    release_time: float # Time in seconds from t=0
    fuse_time: float # Detonation delay after release

# A complete plan for a single UAV
@dataclass
class UAVMissionPlan:
    uav_id: str
    actions: List[BombDropAction] = field(default_factory=list)

# The final output: a collection of all UAV plans
@dataclass
class DefenseStrategy:
    mission_plans: Dict[str, UAVMissionPlan] = field(default_factory=dict)
    
# Represents the shared understanding of the battlefield
@dataclass
class WorldModel:
    missiles: Dict[str, Missile]
    uavs: Dict[str, UAV]
    true_target_center: Vector3
    # This can be updated with predicted states in a more advanced version
