#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

class VelocityToTrajectoryNode(Node):
    def __init__(self):
        super().__init__('velocity_to_trajectory_node')

        self.subscription = self.create_subscription(
            Twist,
            '/ppo_cmd_vel',
            self.cmd_vel_callback,
            10
        )

        self.publisher_ = self.create_publisher(
            JointTrajectory,
            '/joint_trajectory_controller/joint_trajectory',
            10
        )

        # Robot kinematics
        self.Lx = 0.23  # half-length (m)
        self.Ly = 0.185  # half-width (m)
        self.R = 0.098  # wheel radius (m)

        self.wheel_joints = [
            "front_left_wheel", "front_right_wheel",
            "rear_left_wheel", "rear_right_wheel"
        ]

        self.last_position = [0.0, 0.0, 0.0, 0.0]

    def cmd_vel_callback(self, msg: Twist):
        vx = msg.linear.x
        vy = msg.linear.y
        vw = msg.angular.z

        # Inverse kinematics for omnidirectional Ridgeback
        L = self.Lx + self.Ly
        vel_fl = (1 / self.R) * (vx - vy - L * vw)
        vel_fr = (1 / self.R) * (vx + vy + L * vw)
        vel_rl = (1 / self.R) * (vx + vy - L * vw)
        vel_rr = (1 / self.R) * (vx - vy + L * vw)

        velocities = [vel_fl, vel_fr, vel_rl, vel_rr]

        traj_msg = JointTrajectory()
        traj_msg.joint_names = self.wheel_joints

        point = JointTrajectoryPoint()
        point.velocities = velocities
        point.positions = self.last_position  # dummy for now
        point.time_from_start.sec = 0
        point.time_from_start.nanosec = int(1e8)  # 0.1 sec

        traj_msg.points.append(point)
        self.publisher_.publish(traj_msg)

        self.get_logger().info(f"[JTC] Published velocities: {velocities}")

def main(args=None):
    rclpy.init(args=args)
    node = VelocityToTrajectoryNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
