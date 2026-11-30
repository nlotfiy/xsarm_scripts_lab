#!/usr/bin/env python3

"""
Move the gripper above a block found by the camera, to check the camera calibration and tune
the pick (an instructor tool; the students compute their own joint angles).

Needs the driver, the camera and a camera calibration (`calibrate_camera`):

    ros2 launch xsarm_scripts arm.launch.py robot_model:=vx300s
    ros2 launch xsarm_scripts camera.launch.py
    ros2 run xsarm_scripts go_to_object                 # 80 mm above the block's tag
    ros2 run xsarm_scripts go_to_object --height 0.08 --tag 12

The block tag is measured with the arm at its home pose, converted to the base frame with
the calibration, and the gripper is sent there pointing straight down, its fingers closing
across a pair of the block's sides (the pair that needs the least wrist rotation), at
`--height` above the tag (the top of the block). The supervisor's own IK solves the pose.
`--height` is measured from the gripper point (`ee_gripper_link`, between the finger pads)
and the fingertips reach about 26 mm below it, so the default 0.08 leaves them about 54 mm above
the block: room for the camera's error and the arm's sag (not seen by the joints) before
stepping down with d / -.

Then, in the terminal:
    u / d    up / down 10 mm        + / -    up / down 2 mm
    o / c    open / close the gripper
    r        home, measure the block again, and go back above it
    q        home, sleep, quit
After each move it prints where the gripper was sent and where the joints say it is.
"""

import argparse
import sys
import time

import numpy as np

from xsarm_scripts.find_object import measure
from xsarm_scripts.vision.tags import (
    BLOCK_TAG_SIZE, block_tag_ids, CameraFeed, default_calibration_path, load_calibration,
    station_number)

FINGERTIP_DROP = 0.026  # [m] fingertips below ee_gripper_link with the gripper pointing down


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def block_in_base(feed, detector, T_base_camera, ids, wanted):
    """Return (tag id, 4x4 tag pose in the base frame), or (None, reason)."""
    found = measure(feed, detector, ids)
    if wanted is not None:
        found = {i: v for i, v in found.items() if i == wanted}
    if not found:
        return None, 'no block tag seen' + (f' (looking for id {wanted})' if wanted else '')
    tag_id, (T_camera_tag, frames) = min(found.items())
    if frames < 3:
        return None, f'tag {tag_id} seen in {frames} frames only'
    return tag_id, T_base_camera @ T_camera_tag


def grasp_pose(T_base_tag, pitch):
    """
    Roll, pitch, yaw for `set_ee_pose_components` above the tag.

    The waist turns towards the block (yaw); with the gripper pointing down, the fingers close
    along the horizontal direction yaw - roll + 90 deg, which must be one of the block's side
    directions (the tag's x axis + k * 90 deg); the k with the smallest wrist roll is taken.
    A tilted gripper (pitch below 90 deg) keeps roll 0, the fingers closing horizontally
    across the arm's line of reach, whatever the block's turn.
    """
    x, y = T_base_tag[0, 3], T_base_tag[1, 3]
    yaw = float(np.arctan2(y, x))
    if abs(pitch - np.pi / 2) > 1e-6:
        return 0.0, pitch, yaw
    side = float(np.arctan2(T_base_tag[1, 0], T_base_tag[0, 0]))
    rolls = [wrap(yaw + np.pi / 2 - (side + k * np.pi / 2)) for k in range(4)]
    roll = min(rolls, key=abs)
    return roll, pitch, yaw


def main():
    parser = argparse.ArgumentParser(
        description='Move the gripper above the block the camera sees.')
    parser.add_argument('--height', type=float, default=0.08,
                        help='gripper point above the block tag [m] (default %(default)s)')
    parser.add_argument('--min-height', type=float, default=0.035,
                        help='never go lower than this above the tag [m] (default %(default)s; '
                             'the block is not an obstacle the supervisor knows about)')
    parser.add_argument('--tag', type=int, default=None,
                        help='block tag id (default: the lowest seen)')
    parser.add_argument('--pitch', type=float, default=90.0,
                        help='gripper pitch [deg], 90 = straight down (default %(default)s); '
                             'less for blocks far from the base')
    parser.add_argument('--calibration', default=default_calibration_path(),
                        help='camera calibration (default %(default)s)')
    parser.add_argument('--station', type=int, default=None)
    parser.add_argument('--tag-size', type=float, default=BLOCK_TAG_SIZE,
                        help='edge of the black square of the block tags [m] '
                             '(default %(default)s)')
    parser.add_argument('--moving-time', type=float, default=3.0)
    parser.add_argument('--robot-model', default='vx300s')
    args = parser.parse_args()

    try:
        T_base_camera = load_calibration(args.calibration)
    except FileNotFoundError:
        sys.exit(f'No camera calibration at {args.calibration}: run '
                 '`ros2 run xsarm_scripts calibrate_camera` first, or give --calibration.')
    station = station_number(args.station)
    ids = block_tag_ids(station)
    pitch = np.radians(args.pitch)

    from interbotix_common_modules.common_robot.robot import robot_shutdown, robot_startup
    from xsarm_scripts.supervisor import MotionRejected, SupervisedManipulator

    bot = SupervisedManipulator(robot_model=args.robot_model)
    robot_startup()
    feed = CameraFeed('go_to_object_camera')
    log = bot.get_node().get_logger()
    try:
        if not feed.wait_ready():
            sys.exit('No image from the camera. Is `ros2 launch xsarm_scripts camera.launch.py` '
                     'running (and on the same ROS_DOMAIN_ID)?')
        detector = feed.detector({i: args.tag_size for i in ids})
        print(f'Station {station}, calibration {args.calibration}')

        def locate():
            bot.arm.go_to_home_pose(moving_time=args.moving_time)
            tag_id, T = block_in_base(feed, detector, T_base_camera, ids, args.tag)
            if tag_id is None:
                print(f'  {T}; is the block in view and not under the arm?')
                return None
            side = np.degrees(np.arctan2(T[1, 0], T[0, 0]))
            print(f'Block tag {tag_id}: base frame ({T[0, 3]:+.4f}, {T[1, 3]:+.4f}, '
                  f'{T[2, 3]:+.4f}) m, side at {side:+.1f} deg, '
                  f'{np.hypot(T[0, 3], T[1, 3]):.3f} m from the base axis')
            return T

        def go(T_tag, height):
            roll, p, yaw = grasp_pose(T_tag, pitch)
            target = T_tag[:3, 3] + [0, 0, height]
            tips = (f' (fingertips about {(height - FINGERTIP_DROP) * 1000:.0f} mm above)'
                    if args.pitch == 90 else ', tilted: fingers not turned to the block')
            print(f'  -> gripper to ({target[0]:+.4f}, {target[1]:+.4f}, {target[2]:+.4f}) m, '
                  f'{height * 1000:.0f} mm above the tag{tips}, roll '
                  f'{np.degrees(roll):+.1f}, pitch {np.degrees(p):.0f}, '
                  f'yaw {np.degrees(yaw):+.1f} deg')
            try:
                bot.arm.set_ee_pose_components(
                    x=target[0], y=target[1], z=target[2], roll=roll, pitch=p, yaw=yaw,
                    moving_time=args.moving_time)
            except MotionRejected as rejection:
                print(f'  refused: {rejection}')
                if 'SUP_NO_SOLUTION' in str(rejection) and args.pitch > 45:
                    print('  (try a smaller --pitch, e.g. --pitch 60, for blocks far out)')
                return False
            time.sleep(0.5)  # let the arm settle before reading where it is
            measured = bot.arm.get_ee_pose()[:3, 3]
            error = (measured - target) * 1000
            print(f'     joints say ({measured[0]:+.4f}, {measured[1]:+.4f}, '
                  f'{measured[2]:+.4f}) m: {error[0]:+.1f}, {error[1]:+.1f}, '
                  f'{error[2]:+.1f} mm from the command (arm sag)')
            return True

        bot.gripper.release()
        T_tag = locate()
        height = max(args.height, args.min_height)
        # with no block, or the first move refused, there is nothing to tune: park
        key = '' if T_tag is not None and go(T_tag, height) else 'q'
        while key != 'q':
            key = input('[u/d 10 mm, +/- 2 mm, o/c gripper, r re-measure, q quit] ').strip()
            step = {'u': 0.010, 'd': -0.010, '+': 0.002, '-': -0.002}.get(key)
            if step is not None:
                new = round(height + step, 4)
                if new < args.min_height:
                    print(f'  not below {args.min_height * 1000:.0f} mm above the tag '
                          '(--min-height)')
                    continue
                if go(T_tag, new):
                    height = new
            elif key == 'o':
                bot.gripper.release()
            elif key == 'c':
                bot.gripper.grasp()
            elif key == 'r':
                found = locate()
                if found is not None:
                    T_tag = found
                    go(T_tag, height)
        bot.arm.go_to_home_pose(moving_time=args.moving_time)
        bot.arm.go_to_sleep_pose(moving_time=args.moving_time)
    except MotionRejected as rejection:
        log.error(f'Stopped: {rejection}')
        sys.exit(1)
    except (KeyboardInterrupt, EOFError):
        print('\nStopped; the arm holds its position.')
    finally:
        feed.shutdown()
        robot_shutdown()


if __name__ == '__main__':
    main()
