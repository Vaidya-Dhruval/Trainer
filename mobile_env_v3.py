import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
from mujoco import MjModel, MjData


class MobileManipulatorEnvV3(gym.Env):
    def __init__(self):
        super().__init__()

        # Load MuJoCo model
        model_path = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "../mujoco_accessories/mujoco/combined/combined_default.xml"
            )
        )
        self.model = MjModel.from_xml_path(model_path)
        self.data = MjData(self.model)

        # Actuator indices
        self.base_actuators = [0, 1, 2, 3]  # front-left, rear-left, front-right, rear-right wheels / or x-y-yaw
        self.arm_actuators = [4, 5, 6, 7, 8, 9]  # UR5e arm joints
        total_actuators = len(self.base_actuators) + len(self.arm_actuators)

        # Action space: 3 base commands (vx, vy, yaw_rate) + 6 arm joint commands
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(9,), dtype=np.float32)

        # Observation space: qpos + qvel + goal
        obs_dim = self.model.nq + self.model.nv + 3
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        # Task setup
        self.max_steps = 500
        self.step_count = 0
        self.goal_threshold = 0.05

        # End-effector site ID
        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        if self.ee_site_id == -1:
            raise ValueError("Site 'ee_site' not found in MuJoCo model!")

        self.prev_action = np.zeros(self.action_space.shape, dtype=np.float32)
        self.reset_goal()

    def reset_goal(self):
        self.goal = np.random.uniform(
            low=[0.3, -0.3, 0.4],
            high=[0.7, 0.3, 0.6]
        ).astype(np.float32)

    def get_end_effector_position(self):
        return self.data.site_xpos[self.ee_site_id]

    def _get_obs(self):
        return np.concatenate([self.data.qpos, self.data.qvel, self.goal]).astype(np.float32)

    def omni_base_kinematics(self, vx, vy, yaw_rate):
        r = 0.098   # wheel radius in meters
        l = 0.265   # half of wheelbase/track, assuming square config

        # Mapping (vx, vy, yaw_rate) → [FL, RL, FR, RR] wheel velocities
        w_fl = (1 / r) * (vx - vy - l * yaw_rate)
        w_rl = (1 / r) * (vx + vy - l * yaw_rate)
        w_fr = (1 / r) * (vx + vy + l * yaw_rate)
        w_rr = (1 / r) * (vx - vy + l * yaw_rate)
        return [w_fl, w_rl, w_fr, w_rr]

    def compute_reward(self, action):
        ee_pos = self.get_end_effector_position()
        base_pos = self.data.qpos[:2]
        base_distance = np.linalg.norm(base_pos[:2] - self.goal[:2])
        ee_distance = np.linalg.norm(ee_pos - self.goal)

        reward = - (0.7 * ee_distance + 0.3 * base_distance)
        if ee_distance < self.goal_threshold:
            reward += 10.0

        reward -= 0.01 * np.sum(np.square(action - self.prev_action))
        self.prev_action = action.copy()
        return reward, ee_distance

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.step_count = 0
        self.reset_goal()
        self.prev_action[:] = 0
        return self._get_obs(), {}

    def step(self, action):
        assert action.shape[0] == 9, f"Expected 9D action, got {action.shape}"

        self.step_count += 1

        # Extract base motion commands (vx, vy, yaw)
        vx, vy, yaw_rate = action[0], action[1], action[2]
        wheel_vels = self.omni_base_kinematics(vx, vy, yaw_rate)
        self.data.ctrl[self.base_actuators] = wheel_vels

        # Extract and apply arm joint commands
        self.data.ctrl[self.arm_actuators] = action[3:]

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
