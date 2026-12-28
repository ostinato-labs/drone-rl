This is the simulation portion of [VITA-EPFL CrowdNav](https://github.com/vita-epfl/CrowdNav/tree/20d678085c06831e658a65b9e20c8bb6f6ecdc10/crowd_sim), MIT, see LICENSE.
The agent, policy and state utilities are from that revision. The environment
retains CrowdSim's step, collision, goal and danger handling. Only static
obstacle scenarios are used. Unused legacy Gym registration, scenario sampling,
training policies and Matplotlib rendering are omitted. Initialization, time
limits, mission events and playback live in the Gymnasium wrapper. Only the
drone can move. RVO2 uses fixed polygons for non-reciprocal obstructions.
