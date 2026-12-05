#!/usr/bin/env python3

"""
Pick a block and drop it in the bin, from joint angles you computed with your own IK.

    ros2 run xsarm_scripts pick_place --init          # writes ~/pick_place_lab/pick_place.yaml
    (fill in the joint angles in that file, or save them with `ik_verify`)
    ros2 launch xsarm_scripts arm.launch.py robot_model:=vx300s use_sim:=true   # try in sim
    ros2 run xsarm_scripts pick_place --step          # Enter before every move
    ros2 run xsarm_scripts pick_place                 # the whole sequence

Sequence: home, open gripper, above_block, at_block, close gripper, above_block, above_bin,
at_bin (if given), open gripper, above_bin, home, sleep. Every move goes through the arm
supervisor, which refuses moves that would hit the table, the arm itself or leave the work
envelope; a refused move stops the script with the arm holding still and the reason printed.
"""

import argparse
import os
import sys

import yaml

JOINTS = ['waist', 'shoulder', 'elbow', 'forearm_roll', 'wrist_angle', 'wrist_rotate']
DEFAULT_FILE = os.path.expanduser('~/pick_place_lab/pick_place.yaml')
REQUIRED = ['above_block', 'at_block', 'above_bin']

TEMPLATE = """\
# Joint angles [rad] for the pick and place, in the order
#   [waist, shoulder, elbow, forearm_roll, wrist_angle, wrist_rotate]
# Compute them with your IK from the block pose (camera -> base frame) and the bin position
# you measured. Replace every null.

above_block: null     # gripper open, about 5-10 cm above the block
at_block: null        # gripper fingers around the block
above_bin: null       # above the bin, high enough to clear its rim
at_bin: null          # optional: lower into the bin before releasing (leave null to skip)

moving_time: 2.0      # [s] shortest time of a move; large moves are slower (0.5 rad/s)
"""


def load(path):
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    missing = [name for name in REQUIRED if data.get(name) is None]
    if missing:
        sys.exit(f'{path}: fill in {", ".join(missing)} first.')
    for name in REQUIRED + ['at_bin']:
        value = data.get(name)
        if value is not None and (not isinstance(value, list) or len(value) != len(JOINTS)):
            sys.exit(f'{path}: {name} must be a list of {len(JOINTS)} joint angles [rad].')
    return data


def main():
    parser = argparse.ArgumentParser(description='Pick and place from joint angles.')
    parser.add_argument('file', nargs='?', default=DEFAULT_FILE,
                        help='joint angle file (default %(default)s)')
    parser.add_argument('--init', action='store_true', help='write an empty file to fill in')
    parser.add_argument('--step', action='store_true', help='wait for Enter before every move')
    parser.add_argument('--robot-model', default='vx300s')
    args = parser.parse_args()

    if args.init:
        if os.path.exists(args.file):
            sys.exit(f'{args.file} exists already; not overwritten.')
        os.makedirs(os.path.dirname(os.path.abspath(args.file)), exist_ok=True)
        with open(args.file, 'w') as f:
            f.write(TEMPLATE)
        print(f'Wrote {args.file}; fill in the joint angles.')
        return
    poses = load(args.file)

    from interbotix_common_modules.common_robot.robot import robot_shutdown, robot_startup
    from xsarm_scripts.pacing import go_home, go_joints, go_sleep
    from xsarm_scripts.supervisor import MotionRejected, SupervisedManipulator

    bot = SupervisedManipulator(robot_model=args.robot_model)
    robot_startup()
    moving_time = float(poses.get('moving_time', 2.0))

    def step(text, action):
        if args.step:
            if input(f'  next: {text}. Enter to go, q to stop: ').strip().lower() == 'q':
                raise KeyboardInterrupt
        else:
            print(f'  {text}')
        action()

    def go(name):
        q = [float(v) for v in poses[name]]
        step(f'move to {name} {[round(v, 3) for v in q]}',
             lambda: go_joints(bot, q, moving_time))

    try:
        step('home pose', lambda: go_home(bot, moving_time))
        step('open the gripper', bot.gripper.release)
        go('above_block')
        go('at_block')
        step('close the gripper', bot.gripper.grasp)
        go('above_block')
        go('above_bin')
        if poses.get('at_bin') is not None:
            go('at_bin')
        step('open the gripper', bot.gripper.release)
        go('above_bin')
        step('home pose', lambda: go_home(bot, moving_time))
        step('sleep pose', lambda: go_sleep(bot, moving_time))
        print('Done.')
    except MotionRejected as rejection:
        bot.get_node().get_logger().error(f'Stopped: {rejection}')
        sys.exit(1)
    except KeyboardInterrupt:
        print('Stopped; the arm holds its position. Use joint_gui or park_arm to bring it home.')
    finally:
        robot_shutdown()


if __name__ == '__main__':
    main()
