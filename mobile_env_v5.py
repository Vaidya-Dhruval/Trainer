# mobile_env_v5.py

import gymnasium as gym
import numpy as np
import mujoco
from mujoco import MjModel, MjData
from gymnasium import spaces
import os


class MobileManipulatorEnvV5(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, render_mode=None):
        model_path = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "../mujoco_accessories/mujoco/combined/combined_default.xml"
            )
        )
        self.model = MjModel.from_xml_path(model_path)
        self.data = MjData(self.model)

        self.sim_steps_per_action = 10
        self.frame_skip = 1

        # Only base control: vx, vy, vw
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # Observation: base pos, goal pos, delta
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32)

        self.goal = self._sample_goal()

    def _sample_goal(self):
        # Sample a reachable 2D goal near current base location
        base_pos = self._get_base_position()
        offset = np.random.uniform(low=-1.0, high=1.0, size=(2,))
        goal = base_pos[:2] + offset
        return np.array([goal[0], goal[1]])

    def _get_base_position(self):
        idx = self.model.body("ridgeback_base_link").id
        return self.data.xpos[idx].copy()

    def _get_base_velocity(self):
        return self.data.qvel[:3].copy()  # vx, vy, vw

    def _apply_action(self, action):
        vx, vy, vw = action
        self.data.ctrl[0] = vx
        self.data.ctrl[1] = vy
        self.data.ctrl[2] = vw

    def _compute_reward(self, obs):
        base_pos = obs[:2]
        goal_pos = obs[6:8]
        dist = np.linalg.norm(base_pos - goal_pos)
        reward = -dist
        return reward, dist

    def get_obs(self):
        base_pos = self._get_base_position()[:2]
        base_vel = self._get_base_velocity()
        goal = self.goal
        delta = goal - base_pos
        return np.concatenate([base_pos, base_vel, goal, delta])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.data.qpos[:] = 0
        self.data.qvel[:] = 0
        self.goal = self._sample_goal()
        mujoco.mj_forward(self.model, self.data)
        return self.get_obs(), {}

    def step(self, action):
        self._apply_action(action)

        for _ in range(self.sim_steps_per_action):
            mujoco.mj_step(self.model, self.data)

        obs = self.get_obs()
        reward, dist = self._compute_reward(obs)
        terminated = dist < 0.2
        truncated = False

        info = {
            "distance_to_goal": dist,
            "base_pos": obs[:2],
            "goal": self.goal
        }

        return obs, reward, terminated, truncated, info

    def get_end_effector_position(self):
        return np.array([0.0, 0.0, 0.0])  # Dummy for logging compatibility

    def close(self):
        pass
