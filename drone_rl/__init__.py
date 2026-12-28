"""Mock-only drone recovery training."""
from gymnasium.envs.registration import register

register(id="DroneCleanup-v0", entry_point="drone_rl.env:DroneCleanupEnv")
register(id="DroneWaypoints-v0", entry_point="drone_rl.waypoints:WaypointEnv")
