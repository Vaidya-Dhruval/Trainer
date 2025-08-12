import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
from mujoco import MjModel, MjData


class MobileManipulatorEnvV2(gym.Env):
    def __init__(self):
        super().__init__()

        # Load the MuJoCo model
        model_path = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "../mujoco_accessories/mujoco/combined/combined_default.xml"
            )
        )
        self.model = MjModel.from_xml_path(model_path)
        self.data = MjData(self.model)

        # Define actuators
        self.base_actuators = [0, 1]  # left and right wheels
        self.arm_actuators = list(range(2, 8))  # 6 DOF UR5e
        total_actuators = 2 + len(self.arm_actuators)

        # Action space: [linear_velocity, angular_velocity, joint1, ..., joint6]
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(total_actuators,), dtype=np.float32
        )

        # Observation: qpos + qvel + goal (XYZ)
        obs_dim = self.model.nq + self.model.nv + 3
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        # Task setup
        self.max_steps = 300
        self.step_count = 0
        self.goal_threshold = 0.05  # 5cm

        # End-effector site
        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        if self.ee_site_id == -1:
            raise ValueError("Site 'ee_site' not found in the MuJoCo model!")

        self.prev_action = np.zeros(total_actuators, dtype=np.float32)
        self.reset_goal()

    # ---------------------------------------------------------
    # Utility functions
    # ---------------------------------------------------------
    def reset_goal(self):
        """Randomize the goal position within reachable bounds."""
        self.goal = np.random.uniform(
            low=[0.3, -0.3, 0.4],
            high=[0.7, 0.3, 0.6],
        ).astype(np.float32)

    def get_end_effector_position(self):
        return self.data.site_xpos[self.ee_site_id]

    def _get_obs(self):
        return np.concatenate([self.data.qpos, self.data.qvel, self.goal]).astype(np.float32)

    def compute_reward(self, action):
        ee_pos = self.get_end_effector_position()

        # Extract base position (assuming first 2 qpos are base x, y)
        base_pos = self.data.qpos[:2]
        base_xy = base_pos[:2]

        base_distance = np.linalg.norm(base_xy - self.goal[:2])
        ee_distance = np.linalg.norm(ee_pos - self.goal)

        # Main reward: distance to goal
        reward = - (0.7 * ee_distance + 0.3 * base_distance)

        # Bonus for success
        if ee_distance < self.goal_threshold:
            reward += 10.0

        # Smoothness penalty
        reward -= 0.01 * np.sum(np.square(action - self.prev_action))
        self.prev_action = action.copy()

        return reward, ee_distance

    # ---------------------------------------------------------
    # Core Env functions
    # ---------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.step_count = 0
        self.reset_goal()
        self.prev_action[:] = 0
        return self._get_obs(), {}

    def step(self, action):
        self.step_count += 1

        # Base motion mapping
        linear_vel, angular_vel = action[0], action[1]
        wheel_base = 0.5  # distance between wheels
        left_vel = linear_vel - (wheel_base / 2.0) * angular_vel
        right_vel = linear_vel + (wheel_base / 2.0) * angular_vel
        self.data.ctrl[self.base_actuators] = [left_vel, right_vel]

        # Arm control
        self.data.ctrl[self.arm_actuators] = action[2:]

        mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()
        reward, distance = self.compute_reward(action)
        success = distance < self.goal_threshold
        terminated = success or (self.step_count >= self.max_steps)
        truncated = False

        info = {"success": success, "distance_to_goal": distance}
        return obs, reward, terminated, truncated, info

    def render(self):
        print(f"[Step {self.step_count}] EE Pos: {self.get_end_effector_position()}, Goal: {self.goal}")

    def close(self):
        pass
