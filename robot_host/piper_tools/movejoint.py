import argparse
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState


JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")

# 普通 PiPER 的 SDK 名义限位，单位为 rad。
JOINT_LIMITS = {
    "joint1": (-2.617994, 2.617994),
    "joint2": (0.0, 3.141593),
    "joint3": (-2.967060, 0.0),
    "joint4": (-1.745330, 1.745330),
    "joint5": (-1.221730, 1.221730),
    "joint6": (-2.967060, 2.967060),
}


class MoveJointNode(Node):
    def __init__(self):
        super().__init__("my_piper_move_joint")
        self.positions = None

        self.feedback_subscription = self.create_subscription(
            JointState,
            "/feedback/joint_states",
            self.on_joint_feedback,
            qos_profile_sensor_data,
        )
        self.command_publisher = self.create_publisher(
            JointState, "/control/move_j", 10
        )

    def on_joint_feedback(self, msg):
        positions = dict(zip(msg.name, msg.position))
        if all(
            name in positions and math.isfinite(positions[name])
            for name in JOINT_NAMES
        ):
            self.positions = positions

    def move(self, joint, delta_deg, execute):
        deadline = time.monotonic() + 3.0
        while rclpy.ok() and self.positions is None and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)

        if self.positions is None:
            self.get_logger().error("没有收到完整的六轴反馈。")
            return 1

        current = self.positions
        target = {name: current[name] for name in JOINT_NAMES}
        target[joint] += math.radians(delta_deg)

        for name, angle in target.items():
            lower, upper = JOINT_LIMITS[name]
            if not lower <= angle <= upper:
                self.get_logger().error(
                    f"{name} 目标 {math.degrees(angle):.3f}° 超出配置限位。"
                )
                return 1

        self.get_logger().info(
            f"{joint}: {math.degrees(current[joint]):.3f}°"
            f" -> {math.degrees(target[joint]):.3f}°"
        )

        if not execute:
            self.get_logger().info("预览完成，未发布目标。")
            return 0

        if self.command_publisher.get_subscription_count() == 0:
            self.get_logger().error("/control/move_j 没有匹配的订阅端。")
            return 1

        command = JointState()
        command.header.stamp = self.get_clock().now().to_msg()
        command.name = list(JOINT_NAMES)
        command.position = [target[name] for name in JOINT_NAMES]

        self.positions = None
        self.command_publisher.publish(command)
        self.get_logger().info("已发布一次目标，等待位置反馈。")

        tolerance = math.radians(0.25)
        deadline = time.monotonic() + 5.0
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.positions is not None and all(
                abs(self.positions[name] - target[name]) <= tolerance
                for name in JOINT_NAMES
            ):
                self.get_logger().info("六轴反馈位置均已进入目标容差。")
                return 0

        self.get_logger().error("目标已发布，但 5 秒内未从反馈确认到位。")
        return 1


def main():
    parser = argparse.ArgumentParser(description="PiPER 单关节相对点动")
    parser.add_argument("joint", choices=JOINT_NAMES)
    parser.add_argument("delta_deg", type=float)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if not 0.5 <= abs(args.delta_deg) <= 10.0:
        parser.error("本练习的点动幅度须在 0.5° 到 2° 之间，可带正负号。")

    rclpy.init(args=[])
    node = MoveJointNode()
    try:
        return node.move(args.joint, args.delta_deg, args.execute)
    except KeyboardInterrupt:
        return 130
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
