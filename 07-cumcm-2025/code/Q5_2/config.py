# HERA_Defense_System/config.py

from utils import Vector3, Missile, UAV

# --- Physical Constants ---
GRAVITY_ACCEL = 9.8
SMOKE_SINK_SPEED = 3.0
SMOKE_EFFECTIVE_RADIUS = 10.0
SMOKE_EFFECTIVE_DURATION = 20.0
UAV_MIN_SPEED = 70.0
UAV_MAX_SPEED = 140.0
BOMB_DROP_INTERVAL = 1.0

# --- Simulation Parameters ---
SIM_TIME_STEP = 0.1 # s, for evaluation
SIM_DURATION = 100 # s, max time for simulation

# --- HERA Architecture Parameters ---
VALIDATION_SUCCESS_THRESHOLD = 5.0 # Min acceptable total weighted coverage time
MAX_REPLANNING_LOOPS = 2 # To prevent infinite loops

# --- Scenario Definition ---
TRUE_TARGET_CENTER = Vector3(0, 200, 10) # Top center of the cylinder

MISSILES_DATA = {
    "M1": Missile("M1", Vector3(20000, 0, 2000)),
    "M2": Missile("M2", Vector3(19000, 600, 2100)),
    "M3": Missile("M3", Vector3(18000, -600, 1900)),
}

UAVS_DATA = {
    "FY1": UAV("FY1", Vector3(17800, 0, 1800)),
    "FY2": UAV("FY2", Vector3(12000, 1400, 1400)),
    "FY3": UAV("FY3", Vector3(6000, -3000, 700)),
    "FY4": UAV("FY4", Vector3(11000, 2000, 1800)),
    "FY5": UAV("FY5", Vector3(13000, -2000, 1300)),
}
