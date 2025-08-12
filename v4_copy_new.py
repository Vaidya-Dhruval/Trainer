import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
from mujoco import MjModel, MjData

class MobileManipulatorEnvV4(gym.Env):
    def __init__(self):
        super().__init__()

        model_path = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "../mujoco_accessories/mujoco/combined/combined_default.xml"
            )
        )
        self.model = MjModel.from_xml_path(model_path)
        self.data = MjData(self.model)

        self.base_actuators = [0, 1, 2]  # vx, vy, yaw
        self.arm_actuators = [3, 4, 5, 6, 7, 8]

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(9,), dtype=np.float32)

        obs_dim = self.model.nq + self.model.nv + 3 + 3  # qpos + qvel + goal + previous base command
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self.max_steps = 100
        self.step_count = 0
        self.goal_threshold = 0.05

        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        if self.ee_site_id == -1:
            raise ValueError("Site 'ee_site' not found in MuJoCo model!")

        self.prev_action = np.zeros(9, dtype=np.float32)
        self.prev_base_pos = np.zeros(3)
        self.reset_goal()

    def reset_goal(self):
        self.goal = np.random.uniform(low=[0.3, -0.3, 0.4], high=[0.7, 0.3, 0.6]).astype(np.float32)

    def get_end_effector_position(self):
        return self.data.site_xpos[self.ee_site_id]

    def _get_obs(self):
        return np.concatenate([self.data.qpos, self.data.qvel, self.goal, self.prev_action[:3]]).astype(np.float32)

    def compute_reward(self, action):
        ee_pos = self.get_end_effector_position()
        base_pos = self.data.qpos[:3]
        base_distance = np.linalg.norm(base_pos[:2] - self.goal[:2])
        ee_distance = np.linalg.norm(ee_pos - self.goal)

        reward = - (0.7 * ee_distance + 0.3 * base_distance)

        if ee_distance < self.goal_threshold:
            reward += 10.0

        # Penalize jitter or unwanted drift
        action_change_penalty = 0.01 * np.sum((action - self.prev_action) ** 2)
        reward -= action_change_penalty

        # Penalize diagonal motion while turning (uncoordinated base movement)
        drift_penalty = 0.0
        if abs(action[2]) > 0.1 and (abs(action[0]) > 0.05 or abs(action[1]) > 0.05):
            drift_penalty = 0.05 * (abs(action[0]) + abs(action[1]))
            reward -= drift_penalty

        self.prev_action = action.copy()
        return reward, ee_distance, drift_penalty

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.step_count = 0
        self.reset_goal()
        self.prev_action[:] = 0
        self.prev_base_pos = self.data.qpos[:3].copy()
        return self._get_obs(), {}

    def step(self, action):
        assert action.shape[0] == 9, f"Expected 9D action, got {action.shape}"

        self.step_count += 1

        self.data.ctrl[self.base_actuators] = action[0:3]
        self.data.ctrl[self.arm_actuators] = action[3:]

        mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()
        reward, ee_distance, drift_penalty = self.compute_reward(action)
        success = ee_distance < self.goal_threshold
        terminated = success or (self.step_count >= self.max_steps)
        truncated = False

        base_delta = np.linalg.norm(self.data.qpos[:3] - self.prev_base_pos)
        self.prev_base_pos = self.data.qpos[:3].copy()
        base_stuck = base_delta < 1e-4

        info = {
            "success": success,
            "ee_distance": ee_distance,
            "drift_penalty": drift_penalty,
            "base_stuck": base_stuck
        }
        return obs, reward, terminated, truncated, info

    def render(self):
        print(f"[Step {self.step_count}] EE Pos: {self.get_end_effector_position()}, Goal: {self.goal}")

    def close(self):
        pass
