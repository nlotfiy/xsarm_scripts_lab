#!/usr/bin/env python3

"""
Move the gripper above a block found by the camera, then fine-tune its pose with single
keys, and read the pose the gripper has there, T_base_ee.

Needs the driver, the camera and a camera calibration (`calibrate_camera`):

    ros2 launch xsarm_scripts arm.launch.py robot_model:=vx300s
    ros2 launch xsarm_scripts camera.launch.py
    ros2 run xsarm_scripts go_to_object                 # 80 mm above the block's tag
    ros2 run xsarm_scripts go_to_object --height 0.1 --tag 12

The block tag is measured with the arm at its home pose and converted to the base frame with
the calibration. The gripper goes to `--clearance` above the tag, then straight down to
`--height` above it, pointing straight down, its fingers closing across a pair of the block's
sides. Heights are those of the gripper frame (`ee_gripper_link`, between the finger pads);
the fingertips reach about 26 mm below it, so the default 0.08 leaves them about 54 mm above
the block: room for the camera's error and the arm's sag before stepping down.

Fine-tuning, one key at a time (no Enter):
    x  y  z      choose the axis to move along (base frame: x forward, y left, z up)
    t            choose turning the fingers about the vertical
    +  -         one step along / about the axis chosen (= works as +)
    [  ]         smaller / larger step: 1, 2, 5, 10, 20 mm (turning: 1, 2, 5, 10, 15 deg)
    o  c         open / close the gripper
    p            print the pose again
    r            lift, home, measure the block again, go back above it
    q            lift, home, sleep, quit
For example x + + + moves 3 steps forward, then z - - goes 2 steps down. Keys pressed while
the arm moves are dropped. The gripper is never sent lower than `--min-height` above the
tag. After each move it prints T_base_ee, the pose of the gripper frame in the base frame
(from the joints commanded), its offset from the block tag, and where the joints really
are (the arm droops a few mm under gravity). Before going home it always rises straight up
to `--clearance` above the tag, so it does not knock the block over.
"""

import argparse
import os
import sys
import time

import numpy as np

from xsarm_scripts.find_object import measure
from xsarm_scripts.vision.tags import (
    BLOCK_TAG_SIZE, block_tag_ids, CameraFeed, default_calibration_path, format_matrix,
    load_calibration, station_number)

FINGERTIP_DROP = 0.026  # [m] fingertips below ee_gripper_link with the gripper pointing down
STEPS_MM = [1, 2, 5, 10, 20]
STEPS_DEG = [1, 2, 5, 10, 15]
KEYS_HELP = ('keys: x y z axis, t turn, + - step, [ ] step size, o c gripper, p print, '
             'r re-measure, q quit')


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


class Keys:
    """
    Single key presses from the terminal, without Enter (cbreak mode: Ctrl+C still works).
    Without a terminal (input piped in), the characters of the input are the keys.
    """

    def __init__(self, stream=sys.stdin):
        self.stream = stream
        self.fd = stream.fileno()
        self.tty = os.isatty(self.fd)
        self._saved = None

    def __enter__(self):
        if self.tty:
            import termios
            import tty
            self._saved = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        return self

    def __exit__(self, *exc):
        if self._saved is not None:
            import termios
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self._saved)

    def read(self):
        """The next key; raises EOFError at the end of piped input."""
        data = os.read(self.fd, 1)
        if not data:
            raise EOFError
        return data.decode(errors='ignore')

    def drop_pending(self):
        """Forget keys pressed while the arm was moving."""
        if self.tty:
            import termios
            termios.tcflush(self.fd, termios.TCIFLUSH)


class Tuner:
    """The commanded gripper pose and the moves that change it."""

    def __init__(self, bot, args, fk):
        self.bot = bot
        self.args = args
        self.fk = fk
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
        T = self.fk(self.bot.arm.get_joint_commands())
        offset = (T[:3, 3] - self.T_tag[:3, 3]) * 1000
        measured = self.bot.arm.get_ee_pose()[:3, 3]
        sag = (measured - T[:3, 3]) * 1000
        tips = (f', fingertips about {offset[2] - FINGERTIP_DROP * 1000:.0f} mm above the block'
                if self.down else '')
        print('\n  T_base_ee =')
        print(format_matrix(T, indent='    '))
        print(f'  from the block tag: ({offset[0]:+.0f}, {offset[1]:+.0f}, {offset[2]:+.0f}) mm'
              + tips)
        if self.down:
            side = np.degrees(wrap(self.jaw - block_side(self.T_tag)))
            print(f'  fingers close along {side:+.0f} deg from the tag x axis')
        print(f'  the joints really are {sag[0]:+.1f}, {sag[1]:+.1f}, {sag[2]:+.1f} mm from it '
              '(x, y, z)', flush=True)


def main():
    parser = argparse.ArgumentParser(
        description='Move the gripper above the block the camera sees, then tune its pose.')
    parser.add_argument('--height', type=float, default=0.08,
                        help='gripper frame above the block tag at first [m] '
                             '(default %(default)s)')
    parser.add_argument('--min-height', type=float, default=0.035,
                        help='never go lower than this above the tag [m] (default %(default)s; '
                             'the block is not an obstacle the supervisor knows about)')
    parser.add_argument('--clearance', type=float, default=0.12,
                        help='gripper height above the tag it comes down from and rises to '
                             'before going home [m] (default %(default)s)')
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
    from interbotix_xs_modules.xs_robot import mr_descriptions as mrd
    from xsarm_scripts.supervisor import MotionRejected, SupervisedManipulator
    from xsarm_scripts.supervisor.ik import AnalyticIK

    fk = AnalyticIK(getattr(mrd, args.robot_model)).fk
    bot = SupervisedManipulator(robot_model=args.robot_model)
    robot_startup()
    feed = CameraFeed('go_to_object_camera')
    log = bot.get_node().get_logger()
    tuner = Tuner(bot, args, fk)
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
        axis, size = 'z', 3  # STEPS_* index: 10 mm, 10 deg

        def status():
            if axis == 't':
                return f'[turn fingers, step {STEPS_DEG[size]} deg]'
            return f'[{axis} axis, step {STEPS_MM[size]} mm]'

        with Keys() as keys:
            if tuning:
                print(KEYS_HELP)
                print(status(), flush=True)
            while tuning:
                key = keys.read().lower()
                moved = False
                if key and key in 'xyzt':
                    axis = key
                    print(status(), flush=True)
                elif key in ('+', '=', '-'):
                    sign = -1 if key == '-' else 1
                    if tuner.target is None:
                        print('  no block to work on: r measures again, q quits')
                    elif axis == 't':
                        print(f'  turn {sign * STEPS_DEG[size]:+d} deg', flush=True)
                        tuner.turn(np.radians(sign * STEPS_DEG[size]))
                        moved = True
                    else:
                        delta = np.zeros(3)
                        delta['xyz'.index(axis)] = sign * STEPS_MM[size] / 1000
                        print(f'  {axis} {sign * STEPS_MM[size]:+d} mm', flush=True)
                        tuner.move(delta)
                        moved = True
                    if moved:
                        print(status(), flush=True)
                elif key in ('[', ']'):
                    size = max(0, size - 1) if key == '[' else min(len(STEPS_MM) - 1, size + 1)
                    print(status(), flush=True)
                elif key == 'o':
                    bot.gripper.release()
                    moved = True
                elif key == 'c':
                    bot.gripper.grasp()
                    moved = True
                elif key == 'p':
                    if tuner.target is not None:
                        tuner.report()
                elif key == 'r':
                    if lift_and_home():
                        found = locate()
                        if found is not None:
                            T_tag = found
                            tuner.approach(T_tag)
                    moved = True
                    print(status(), flush=True)
                elif key == 'q':
                    if lift_and_home():
                        break
                    moved = True
                elif key in ('h', '?'):
                    print(KEYS_HELP, flush=True)
                if moved:
                    keys.drop_pending()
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
