import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
from mujoco import MjModel, MjData

class MobileManipulatorEnvV4(gym.Env):
    def __init__(self):
        super().__init__()

        # Load model
        model_path = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "../mujoco_accessories/mujoco/combined/combined_default.xml"
            )
        )
        self.model = MjModel.from_xml_path(model_path)
        self.data = MjData(self.model)

        # Actuator index mapping
        self.wheel_actuators = [0, 1, 2 ]        # 4 wheels
        self.arm_actuators = list(range(3, 9))    # UR5e 6DOF
        total_actuators = len(self.wheel_actuators) + len(self.arm_actuators)

        # Action space: raw control signals for motors
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(total_actuators,), dtype=np.float32)

        # Observation space: qpos + qvel + goal + base joint velocities
        base_vel_dim = len(self.wheel_actuators)
        obs_dim = self.model.nq + self.model.nv + 3 + base_vel_dim
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        # Training control
        self.max_steps = 400
        self.step_count = 0
        self.goal_threshold = 0.05

        # EE tracking
        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        if self.ee_site_id == -1:
            raise ValueError("Site 'ee_site' not found in model!")

        self.prev_action = np.zeros(total_actuators, dtype=np.float32)
        self.reset_goal()

    def reset_goal(self):
        self.goal = np.random.uniform(low=[0.3, -0.3, 0.4], high=[0.7, 0.3, 0.6]).astype(np.float32)

    def get_end_effector_position(self):
        return self.data.site_xpos[self.ee_site_id]

    def _get_obs(self):
        base_vels = self.data.qvel[self._get_wheel_joint_ids()]
        return np.concatenate([self.data.qpos, self.data.qvel, self.goal, base_vels]).astype(np.float32)

    def _get_wheel_joint_ids(self):
        return [self.model.actuator_trnid[i][0] for i in self.wheel_actuators]

    def compute_reward(self, action):
        ee_pos = self.get_end_effector_position()
        base_pos = self.data.qpos[:2]
        base_distance = np.linalg.norm(base_pos[:2] - self.goal[:2])
        ee_distance = np.linalg.norm(ee_pos - self.goal)

        reward = - (0.7 * ee_distance + 0.3 * base_distance)

        # Success bonus
        if ee_distance < self.goal_threshold:
            reward += 10.0

        # Penalize sudden actuator jumps
        reward -= 0.01 * np.sum(np.square(action - self.prev_action))

        # Diagnostic logging
        self._log_diagnostics(action, base_distance, ee_distance)

        self.prev_action = action.copy()
        return reward, ee_distance

    def _log_diagnostics(self, action, base_distance, ee_distance):
        # Monitor for failure conditions or stagnation
        wheel_vels = self.data.qvel[self._get_wheel_joint_ids()]
        avg_wheel_movement = np.mean(np.abs(wheel_vels))

        if avg_wheel_movement < 1e-3 and np.linalg.norm(action[:4]) > 0.1:
            print(f"[WARN] Base not responding to wheel commands at step {self.step_count}")

        arm_joint_vels = self.data.qvel[6:12]  # Assuming UR5e uses these IDs
        avg_arm_movement = np.mean(np.abs(arm_joint_vels))
        if avg_arm_movement < 1e-3 and np.linalg.norm(action[4:]) > 0.1:
            print(f"[WARN] Arm not responding to joint commands at step {self.step_count}")

        print(f"[Step {self.step_count}] EE Dist: {ee_distance:.3f}, Base Dist: {base_distance:.3f}, Avg Wheel Vel: {avg_wheel_movement:.4f}")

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

        # Apply base control
        self.data.ctrl[self.wheel_actuators] = action[0:3]

        # Apply arm control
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
