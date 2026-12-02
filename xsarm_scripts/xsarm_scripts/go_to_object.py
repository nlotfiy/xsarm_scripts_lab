#!/usr/bin/env python3

"""
Move the gripper above a block found by the camera, then let the user move it freely to
check the camera calibration and tune the pick (an instructor tool; the students compute
their own joint angles).

Needs the driver, the camera and a camera calibration (`calibrate_camera`):

    ros2 launch xsarm_scripts arm.launch.py robot_model:=vx300s
    ros2 launch xsarm_scripts camera.launch.py
    ros2 run xsarm_scripts go_to_object                 # 80 mm above the block's tag
    ros2 run xsarm_scripts go_to_object --height 0.1 --tag 12

The block tag is measured with the arm at its home pose and converted to the base frame with
the calibration. The gripper goes to `--clearance` above the tag, then straight down to
`--height` above it, pointing straight down, its fingers closing across a pair of the block's
sides (the pair that needs the least wrist rotation). The supervisor's own IK solves every
pose. Heights are those of the gripper point (`ee_gripper_link`, between the finger pads);
the fingertips reach about 26 mm below it, so the default 0.08 leaves them about 54 mm above
the block: room for the camera's error and the arm's sag (not seen by the joints) before
stepping down.

Then type a command and Enter:
    x+  x-  y+  y-  z+  z-   move one step along the base axes (x forward, y left, z up)
    x 7   z -3               move that many mm
    t+  t-   t 15            turn the fingers one step (5 deg) / that many deg
    u  d                     up / down one step;   s 5   set the step to 5 mm
    o  c                     open / close the gripper
    p                        print the pose again
    r                        lift, home, measure the block again, go back above it
    q                        lift, home, sleep, quit
The gripper is never sent lower than `--min-height` above the tag. After each move it prints
where the gripper was sent, its offset from the block tag, where the joints say it is, and
the joint angles (the form `pick_place.yaml` takes). Before going home it always rises
straight up to `--clearance` above the tag, so it does not knock the block over.
"""

import argparse
import re
import sys
import time

import numpy as np

from xsarm_scripts.find_object import measure
from xsarm_scripts.vision.tags import (
    BLOCK_TAG_SIZE, block_tag_ids, CameraFeed, default_calibration_path, load_calibration,
    station_number)

FINGERTIP_DROP = 0.026  # [m] fingertips below ee_gripper_link with the gripper pointing down
TURN_STEP = 5.0         # [deg]
HELP = ('[x+/x-/y+/y-/z+/z- or "x 7" mm, t+/t- or "t 15" deg, u/d, s N step, o/c gripper, '
        'p pose, r re-measure, q quit] ')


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


def block_side(T_base_tag):
    """Direction of the tag's x axis (a side of the block) in the base frame [rad]."""
    return float(np.arctan2(T_base_tag[1, 0], T_base_tag[0, 0]))


def finger_roll(position, jaw):
    """
    Roll and yaw for a gripper pointing straight down at `position` whose fingers close along
    the horizontal direction `jaw` [rad].

    The waist turns towards the target (yaw); the fingers then close along yaw - roll + 90 deg.
    The gripper is symmetric, so jaw and jaw + 180 deg are the same grasp: the roll with the
    smaller magnitude is taken.
    """
    yaw = float(np.arctan2(position[1], position[0]))
    roll = wrap(yaw + np.pi / 2 - jaw)
    if abs(roll) > np.pi / 2:
        roll = wrap(roll + np.pi)
    return roll, yaw


def grasp_jaw(T_base_tag):
    """Finger direction across the block's sides needing the least wrist roll [rad]."""
    position = T_base_tag[:3, 3]
    side = block_side(T_base_tag)
    return min((side + k * np.pi / 2 for k in range(4)),
               key=lambda jaw: abs(finger_roll(position, jaw)[0]))


def parse(command, step, turn_step):
    """
    Return ('move', array dx dy dz [m]), ('turn', rad), ('step', m), (letter, None),
    or None for a command not understood.
    """
    command = command.strip().lower()
    if command in ('u', 'd'):
        return 'move', np.array([0.0, 0.0, step if command == 'u' else -step])
    m = re.fullmatch(r'([xyzt])\s*([+-])', command) or \
        re.fullmatch(r'([xyzt])\s+([+-]?\d+(?:\.\d*)?)', command)
    if m:
        axis, value = m.groups()
        if value in ('+', '-'):
            sign = 1 if value == '+' else -1
            amount = sign * (turn_step if axis == 't' else step)
        else:
            amount = np.radians(float(value)) if axis == 't' else float(value) / 1000
        if axis == 't':
            return 'turn', amount
        delta = np.zeros(3)
        delta['xyz'.index(axis)] = amount
        return 'move', delta
    m = re.fullmatch(r's\s+(\d+(?:\.\d*)?)', command)
    if m and float(m.group(1)) > 0:
        return 'step', float(m.group(1)) / 1000
    if command in ('o', 'c', 'p', 'r', 'q', ''):
        return command, None
    return None


class Tuner:
    """The commanded gripper pose and the moves that change it."""

    def __init__(self, bot, args):
        self.bot = bot
        self.args = args
        self.pitch = np.radians(args.pitch)
        self.down = abs(args.pitch - 90) < 1e-6
        self.T_tag = None
        self.target = None   # commanded gripper position [m], base frame
        self.jaw = 0.0       # finger direction, gripper pointing down [rad]
        self.roll = 0.0      # wrist roll, tilted gripper [rad]

    def angles(self, position):
        if self.down:
            return finger_roll(position, self.jaw)
        return self.roll, float(np.arctan2(position[1], position[0]))

    def send(self, position):
        """Pose command to `position`; return True if the arm went there."""
        from xsarm_scripts.supervisor import MotionRejected
        roll, yaw = self.angles(position)
        try:
            self.bot.arm.set_ee_pose_components(
                x=position[0], y=position[1], z=position[2], roll=roll, pitch=self.pitch,
                yaw=yaw, moving_time=self.args.moving_time)
        except MotionRejected as rejection:
            print(f'  refused: {rejection}')
            if 'SUP_NO_SOLUTION' in str(rejection) and self.args.pitch > 45:
                print('  (out of reach pointing down? try a smaller --pitch, e.g. --pitch 60)')
            return False
        self.target = np.array(position, float)
        return True

    def vertical(self, dz):
        """Straight up or down by dz [m] from the commanded pose; True if done."""
        from xsarm_scripts.supervisor import MotionRejected
        if abs(dz) < 0.001:
            return True
        try:
            self.bot.arm.set_ee_cartesian_trajectory(
                z=dz, moving_time=max(1.5, abs(dz) / 0.04))
        except MotionRejected as rejection:
            print(f'  straight {"up" if dz > 0 else "down"} refused: {rejection}')
            return False
        self.target = self.target + [0, 0, dz]
        return True

    def approach(self, T_tag):
        """From home: above the block at the clearance height, then straight down."""
        self.T_tag = T_tag
        self.jaw = grasp_jaw(T_tag)
        self.roll = 0.0
        tag = T_tag[:3, 3]
        height = max(self.args.height, self.args.min_height)
        top = tag + [0, 0, max(self.args.clearance, height)]
        print(f'  -> {top[2] - tag[2]:.3f} m above the block, then straight down to '
              f'{height:.3f} m above the tag'
              + ('' if self.down else ' (tilted: fingers not turned to the block)'))
        if not self.send(top):
            return False
        self.vertical(tag[2] + height - top[2])
        self.report()
        return True

    def lift(self):
        """Straight up to the clearance height (if lower); True if the arm is there."""
        if self.target is None:
            return True
        dz = self.T_tag[2, 3] + self.args.clearance - self.target[2]
        if dz <= 0.001:
            return True
        print(f'  lifting {dz * 1000:.0f} mm straight up')
        return self.vertical(dz)

    def move(self, delta):
        new = self.target + delta
        floor = self.T_tag[2, 3] + self.args.min_height
        if new[2] < floor - 1e-6:
            print(f'  not below {self.args.min_height * 1000:.0f} mm above the tag '
                  f'(--min-height)')
            return
        if self.send(new):
            self.report()

    def turn(self, angle):
        if self.down:
            self.jaw = wrap(self.jaw + angle)
        else:
            self.roll = wrap(self.roll + angle)
        if self.send(self.target):
            self.report()
        elif self.down:
            self.jaw = wrap(self.jaw - angle)
        else:
            self.roll = wrap(self.roll - angle)

    def report(self):
        time.sleep(0.5)  # let the arm settle before reading where it is
        t = self.target
        offset = (t - self.T_tag[:3, 3]) * 1000
        roll, yaw = self.angles(t)
        measured = self.bot.arm.get_ee_pose()[:3, 3]
        error = (measured - t) * 1000
        joints = self.bot.arm.get_joint_positions()
        tips = (f', fingertips about {offset[2] - FINGERTIP_DROP * 1000:.0f} mm above the block'
                if self.down else '')
        print(f'  gripper ({t[0]:+.4f}, {t[1]:+.4f}, {t[2]:+.4f}) m; from the tag '
              f'({offset[0]:+.0f}, {offset[1]:+.0f}, {offset[2]:+.0f}) mm{tips}')
        side = np.degrees(wrap(self.jaw - block_side(self.T_tag)))
        print(f'  roll {np.degrees(roll):+.1f}, pitch {np.degrees(self.pitch):.0f}, yaw '
              f'{np.degrees(yaw):+.1f} deg'
              + (f'; fingers close along {side:+.0f} deg from the tag x axis'
                 if self.down else ''))
        print(f'  joints say ({measured[0]:+.4f}, {measured[1]:+.4f}, {measured[2]:+.4f}) m: '
              f'{error[0]:+.1f}, {error[1]:+.1f}, {error[2]:+.1f} mm from the command '
              '(arm sag is not seen here)')
        print('  joints [rad]: [' + ', '.join(f'{q:.4f}' for q in joints) + ']')


def main():
    parser = argparse.ArgumentParser(
        description='Move the gripper above the block the camera sees, then tune its pose.')
    parser.add_argument('--height', type=float, default=0.08,
                        help='gripper point above the block tag at first [m] '
                             '(default %(default)s)')
    parser.add_argument('--min-height', type=float, default=0.035,
                        help='never go lower than this above the tag [m] (default %(default)s; '
                             'the block is not an obstacle the supervisor knows about)')
    parser.add_argument('--clearance', type=float, default=0.12,
                        help='gripper height above the tag it comes down from and rises to '
                             'before going home [m] (default %(default)s)')
    parser.add_argument('--step', type=float, default=0.010,
                        help='step of x+/x-/... [m] (default %(default)s; "s N" changes it)')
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

    from interbotix_common_modules.common_robot.robot import robot_shutdown, robot_startup
    from xsarm_scripts.supervisor import MotionRejected, SupervisedManipulator

    bot = SupervisedManipulator(robot_model=args.robot_model)
    robot_startup()
    feed = CameraFeed('go_to_object_camera')
    log = bot.get_node().get_logger()
    tuner = Tuner(bot, args)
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
            print(f'Block tag {tag_id}: base frame ({T[0, 3]:+.4f}, {T[1, 3]:+.4f}, '
                  f'{T[2, 3]:+.4f}) m, side at {np.degrees(block_side(T)):+.1f} deg, '
                  f'{np.hypot(T[0, 3], T[1, 3]):.3f} m from the base axis')
            return T

        def lift_and_home():
            if not tuner.lift():
                print('  not going home from here: move the gripper up or away first')
                return False
            bot.arm.go_to_home_pose(moving_time=args.moving_time)
            tuner.target = None
            return True

        bot.gripper.release()
        T_tag = locate()
        # with no block, or the first move refused, there is nothing to tune: park
        tuning = T_tag is not None and tuner.approach(T_tag)
        step = args.step
        while tuning:
            command = parse(input(HELP), step, np.radians(TURN_STEP))
            if command is None:
                print('  not understood')
                continue
            kind, value = command
            if kind in ('move', 'turn', 'p') and tuner.target is None:
                print('  no block to work on: r measures again, q quits')
            elif kind == 'move':
                tuner.move(value)
            elif kind == 'turn':
                tuner.turn(value)
            elif kind == 'step':
                step = value
                print(f'  step {step * 1000:.1f} mm')
            elif kind == 'o':
                bot.gripper.release()
            elif kind == 'c':
                bot.gripper.grasp()
            elif kind == 'p':
                tuner.report()
            elif kind == 'r':
                if lift_and_home():
                    found = locate()
                    if found is not None:
                        T_tag = found
                        tuner.approach(T_tag)
            elif kind == 'q':
                if lift_and_home():
                    break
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
