#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from stable_baselines3 import PPO
import gymnasium as gym
import numpy as np
import os

ENV_VERSION = "v5"
ENV_ID = f"MobileManipulator-{ENV_VERSION}"
CHECKPOINT_DIR = "ppo_checkpoints"

class PPOInterfaceNode(Node):
    def __init__(self):
        super().__init__('ppo_interface_node')

        self.publisher_ = self.create_publisher(Twist, '/ppo_cmd_vel', 10)
        self.timer = self.create_timer(0.05, self.timer_callback)

        # Load env
        self.env = gym.make(ENV_ID)
        obs, _ = self.env.reset()
        self.obs = obs

        # Load PPO model
        model_path = self.get_latest_model_path()
        self.model = PPO.load(model_path)

        self.get_logger().info(f"[PPO] Loaded model: {model_path}")

    def get_latest_model_path(self):
        runs = sorted([
            os.path.join(CHECKPOINT_DIR, d)
            for d in os.listdir(CHECKPOINT_DIR)
            if ENV_VERSION in d and os.path.isdir(os.path.join(CHECKPOINT_DIR, d))
        ], key=lambda x: os.path.getmtime(x), reverse=True)

        if not runs:
            raise FileNotFoundError("No PPO runs found.")

        latest_run = runs[0]
        model_files = [f for f in os.listdir(latest_run) if f.endswith(".zip")]
        latest_model = sorted(model_files, key=lambda x: os.path.getmtime(os.path.join(latest_run, x)), reverse=True)[0]
        return os.path.join(latest_run, latest_model)

    def timer_callback(self):
        action, _ = self.model.predict(self.obs, deterministic=True)
        self.obs, _, terminated, truncated, _ = self.env.step(action)

        # Extract vx, vy, vw
        twist_msg = Twist()
        twist_msg.linear.x = float(action[0])  # vx
        twist_msg.linear.y = float(action[1])  # vy (may be zero in vx-only/vw-only)
        twist_msg.angular.z = float(action[2])  # vw
        self.publisher_.publish(twist_msg)

        if terminated or truncated:
            self.obs, _ = self.env.reset()

def main(args=None):
    rclpy.init(args=args)
    node = PPOInterfaceNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
