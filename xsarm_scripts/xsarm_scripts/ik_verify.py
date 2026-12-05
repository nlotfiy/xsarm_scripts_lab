#!/usr/bin/env python3

"""
Check joint angles from your own IK on the arm, fine-tune the gripper pose with single keys,
and get the joint angles and the pose T_base_ee of every pose you keep.

    ros2 launch xsarm_scripts arm.launch.py robot_model:=vx300s            # or use_sim:=true
    ros2 run xsarm_scripts ik_verify 2.18 0.15 0.30 0 1.14 -0.11           # [rad]
    ros2 run xsarm_scripts ik_verify --deg 125 8.6 17 0 65 -6              # [deg]

Joint order: waist, shoulder, elbow, forearm_roll, wrist_angle, wrist_rotate. The arm goes
home, then to the angles given. Every move goes through the arm supervisor: a configuration
that would hit the table or the arm itself, or is outside the joint limits, is refused with
the reason, and the arm stays where it is (try another of your IK solutions with g).

After every move it prints the joint angles and T_base_ee, the pose of the gripper frame
(ee_gripper_link, between the finger pads; at the home pose x points forward along the
fingers, the fingers close along y, z up; the fingertips reach about 26 mm beyond its
origin) in the base frame, from forward kinematics of the joint angles: right after the
move, it must be the T you gave your IK. It also prints how far the joints really are from
the command (the arm droops a few mm under gravity).

Keys (no Enter):
    x  y  z      choose the axis to move the gripper along (base frame: x forward, y left,
                 z up); its orientation is kept
    t            choose turning the gripper about the vertical (base z), through its origin
    +  -         one step along / about the axis chosen (= works as +)
    [  ]         smaller / larger step: 1, 2, 5, 10, 20 mm (turning: 1, 2, 5, 10, 15 deg)
    o  c         open / close the gripper
    1 2 3 4      save the pose as above_block, at_block, above_bin, at_bin in pick_place.yaml
    g            go to other joint angles (typed, then Enter), e.g. from your IK for the bin
    p            print again
    u            rise straight up to --safe-z (0.2 m) if lower
    q            rise straight up to --safe-z, home, sleep, quit
Keys pressed while the arm moves are dropped. The block is not an obstacle the supervisor
knows about: step down to it with small steps.

Use: your IK for the pose above the block, then fine-tune down to the grasp (save 1 above
it, 2 at it), then g with your IK for the pose above the bin (save 3, and 4 lower in the
bin if you want). pick_place then runs the sequence from the saved angles.
"""

import argparse
import os
import re
import sys
import time

import numpy as np

from xsarm_scripts.keys import Keys
from xsarm_scripts.pacing import go_home, go_joints as paced_joints, go_sleep, PACE
from xsarm_scripts.pick_place import DEFAULT_FILE, JOINTS, TEMPLATE

STEPS_MM = [1, 2, 5, 10, 20]
STEPS_DEG = [1, 2, 5, 10, 15]
SAVE_KEYS = {'1': 'above_block', '2': 'at_block', '3': 'above_bin', '4': 'at_bin'}
KEYS_HELP = ('keys: x y z axis, t turn, + - step, [ ] step size, o c gripper, '
             '1 2 3 4 save (above_block, at_block, above_bin, at_bin), g new angles, p print, '
             'u up, q quit')


def jog(T, axis, amount):
    """
    The pose T moved by `amount` along base axis 'x', 'y', 'z' [m], or turned by `amount`
    [rad] about the vertical through its origin ('t').
    """
    T = np.array(T, float)
    if axis == 't':
        c, s = np.cos(amount), np.sin(amount)
        T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ T[:3, :3]
    else:
        T['xyz'.index(axis), 3] += amount
    return T


def parse_angles(text, unit):
    """Six numbers from a line of text (commas or spaces), times `unit`; None if not six."""
    values = re.findall(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)', text)
    if len(values) != len(JOINTS):
        return None
    return [float(v) * unit for v in values]


def save_pose(path, name, joints):
    """Write `name: [joints]` into the pick-and-place file, keeping its comments."""
    value = '[' + ', '.join(f'{q:.4f}' for q in joints) + ']'
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w') as f:
            f.write(TEMPLATE)
    with open(path) as f:
        lines = f.read().splitlines()
    pattern = re.compile(rf'^{re.escape(name)}\s*:(.*?)(\s+#.*)?$')
    for i, line in enumerate(lines):
        m = pattern.match(line)
        if m:
            lines[i] = f'{name}: {value}{m.group(2) or ""}'
            break
    else:
        lines.append(f'{name}: {value}')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def format_T(T, indent='    '):
    return '\n'.join(indent + '[' + ', '.join(f'{v:+.4f}' for v in row) + ']' for row in T)


def main():
    parser = argparse.ArgumentParser(
        description='Check IK joint angles on the arm, fine-tune, save them for pick_place.')
    parser.add_argument('joints', nargs='*', type=float,
                        help='six joint angles: waist shoulder elbow forearm_roll wrist_angle '
                             'wrist_rotate (none: start at home)')
    parser.add_argument('--deg', action='store_true', help='joint angles in degrees')
    parser.add_argument('--file', default=DEFAULT_FILE,
                        help='pick-and-place file the poses are saved in (default %(default)s)')
    parser.add_argument('--safe-z', type=float, default=0.20,
                        help='height [m] the gripper rises to, straight up, before going home '
                             '(default %(default)s)')
    parser.add_argument('--moving-time', type=float, default=3.0,
                        help='shortest time of a move [s]; large moves (home, sleep, new angles) '
                             f'are slower, the joint moving most at {PACE} rad/s on average '
                             '(default %(default)s)')
    parser.add_argument('--robot-model', default='vx300s')
    args = parser.parse_args()

    unit = np.pi / 180 if args.deg else 1.0
    start = None
    if args.joints:
        if len(args.joints) != len(JOINTS):
            sys.exit(f'Give {len(JOINTS)} joint angles ({", ".join(JOINTS)}), '
                     f'not {len(args.joints)}.')
        start = [q * unit for q in args.joints]

    from interbotix_common_modules.common_robot.robot import robot_shutdown, robot_startup
    from interbotix_xs_modules.xs_robot import mr_descriptions as mrd
    from xsarm_scripts.supervisor import MotionRejected, SupervisedManipulator
    from xsarm_scripts.supervisor.ik import AnalyticIK

    fk = AnalyticIK(getattr(mrd, args.robot_model)).fk
    bot = SupervisedManipulator(robot_model=args.robot_model)
    robot_startup()
    log = bot.get_node().get_logger()

    def report():
        time.sleep(0.5)  # let the arm settle before reading where it is
        q = np.array(bot.arm.get_joint_commands(), float)
        T = fk(q)
        sag = (bot.arm.get_ee_pose()[:3, 3] - T[:3, 3]) * 1000
        print('\n  joints [rad]: [' + ', '.join(f'{v:.4f}' for v in q) + ']')
        print('  joints [deg]: [' + ', '.join(f'{v:.1f}' for v in np.degrees(q)) + ']')
        print('  T_base_ee =')
        print(format_T(T))
        print(f'  the joints really are {sag[0]:+.1f}, {sag[1]:+.1f}, {sag[2]:+.1f} mm from it '
              '(x, y, z)', flush=True)

    def go_joints(q):
        print('  going to [' + ', '.join(f'{v:.4f}' for v in q) + '] rad', flush=True)
        try:
            paced_joints(bot, q, args.moving_time)
        except MotionRejected as rejection:
            print(f'  refused: {rejection}\n  the arm stays; try another IK solution (g)')
            return False
        report()
        return True

    def rise():
        """Straight up to the safe height if lower; True if the arm is there."""
        z = fk(bot.arm.get_joint_commands())[2, 3]
        dz = args.safe_z - z
        if dz <= 0.002:
            return True
        print(f'  rising {dz * 1000:.0f} mm straight up', flush=True)
        try:
            bot.arm.set_ee_cartesian_trajectory(z=dz, moving_time=max(1.5, dz / 0.04))
        except MotionRejected as rejection:
            print(f'  straight up refused: {rejection}\n  move the gripper up or away first')
            return False
        return True

    try:
        go_home(bot, args.moving_time)
        bot.gripper.release()
        if start is not None:
            go_joints(start)
        else:
            report()
        axis, size = 'z', 3  # STEPS_* index: 10 mm, 10 deg

        def status():
            if axis == 't':
                return f'[turn about vertical, step {STEPS_DEG[size]} deg]'
            return f'[{axis} axis, step {STEPS_MM[size]} mm]'

        print(KEYS_HELP)
        print(status(), flush=True)
        with Keys() as keys:
            while True:
                key = keys.read().lower()
                moved = False
                if key and key in 'xyzt':
                    axis = key
                    print(status(), flush=True)
                elif key in ('+', '=', '-'):
                    sign = -1 if key == '-' else 1
                    if axis == 't':
                        amount = np.radians(sign * STEPS_DEG[size])
                        print(f'  turn {sign * STEPS_DEG[size]:+d} deg', flush=True)
                    else:
                        amount = sign * STEPS_MM[size] / 1000
                        print(f'  {axis} {sign * STEPS_MM[size]:+d} mm', flush=True)
                    T = jog(fk(bot.arm.get_joint_commands()), axis, amount)
                    try:
                        bot.arm.set_ee_pose_matrix(T, moving_time=args.moving_time)
                        report()
                    except MotionRejected as rejection:
                        print(f'  refused: {rejection}')
                    print(status(), flush=True)
                    moved = True
                elif key in ('[', ']'):
                    size = max(0, size - 1) if key == '[' else min(len(STEPS_MM) - 1, size + 1)
                    print(status(), flush=True)
                elif key in SAVE_KEYS:
                    save_pose(args.file, SAVE_KEYS[key], bot.arm.get_joint_commands())
                    print(f'  saved as {SAVE_KEYS[key]} in {args.file}', flush=True)
                elif key == 'g':
                    text = keys.line('  joint angles [' + ('deg' if args.deg else 'rad')
                                     + '], 6 numbers, then Enter (empty: cancel): ')
                    q = parse_angles(text, unit)
                    if q is None:
                        if text.strip():
                            print('  need 6 numbers')
                    else:
                        go_joints(q)
                    print(status(), flush=True)
                    moved = True
                elif key == 'o':
                    bot.gripper.release()
                    moved = True
                elif key == 'c':
                    bot.gripper.grasp()
                    moved = True
                elif key == 'p':
                    report()
                elif key == 'u':
                    if rise():
                        report()
                    moved = True
                elif key == 'q':
                    if rise():
                        break
                    moved = True
                elif key in ('h', '?'):
                    print(KEYS_HELP, flush=True)
                if moved:
                    keys.drop_pending()
        go_home(bot, args.moving_time)
        go_sleep(bot, args.moving_time)
    except MotionRejected as rejection:
        log.error(f'Stopped: {rejection}')
        sys.exit(1)
    except (KeyboardInterrupt, EOFError):
        print('\nStopped; the arm holds its position.')
    finally:
        robot_shutdown()


if __name__ == '__main__':
    main()
