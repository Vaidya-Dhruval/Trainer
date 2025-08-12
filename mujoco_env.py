import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
from mujoco import MjModel, MjData

class MobileManipulatorEnv(gym.Env):
    def __init__(self):
        super().__init__()

        # Path to MuJoCo model
        model_path = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "../mujoco_accessories/mujoco/combined/combined_default.xml"
            )
        )
        self.model = MjModel.from_xml_path(model_path)
        self.data = MjData(self.model)

        # Check if ee_site exists
        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        if self.ee_site_id == -1:
            raise ValueError("The MuJoCo model does not have a site named 'ee_site'.")

        # Action & Observation spaces
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.model.nu,), dtype=np.float32)
        obs_dim = self.model.nq + self.model.nv + 3  # +3 for goal position
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        # Task parameters
        self.max_steps = 200
        self.step_count = 0
        self.goal = np.array([0.5, 0.0, 0.5], dtype=np.float32)  # example goal
        self.goal_threshold = 0.05  # 5cm

    def get_end_effector_position(self):
        return self.data.site_xpos[self.ee_site_id]

    def _get_obs(self):
        return np.concatenate([self.data.qpos, self.data.qvel, self.goal]).astype(np.float32)

    def compute_reward(self):
        ee_pos = self.get_end_effector_position()
        distance = np.linalg.norm(ee_pos - self.goal)
        reward = -distance  # closer = better
        if distance < self.goal_threshold:
            reward += 5.0  # success bonus
        return reward, distance

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.step_count = 0
        return self._get_obs(), {}

    def step(self, action):
        self.step_count += 1
        self.data.ctrl[:] = action
        mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()
        reward, distance = self.compute_reward()
        success = distance < self.goal_threshold

        terminated = success or (self.step_count >= self.max_steps)
        truncated = False
        info = {"success": success, "distance_to_goal": distance}

        return obs, reward, terminated, truncated, info

    def render(self):
        print(f"[Step {self.step_count}] EE Pos: {self.get_end_effector_position()}, Goal: {self.goal}")

    def close(self):
        pass
