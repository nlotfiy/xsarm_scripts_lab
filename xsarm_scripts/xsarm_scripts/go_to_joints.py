#!/usr/bin/env python3

"""
Send the arm to joint angles from your own IK, fine-tune the pose, and read the
transformation the arm actually has there.

    ros2 launch xsarm_scripts arm.launch.py robot_model:=vx300s            # or use_sim:=true
    ros2 run xsarm_scripts go_to_joints 2.18 0.15 0.30 0 1.14 -0.11        # [rad]
    ros2 run xsarm_scripts go_to_joints --deg 125 8.6 17 0 65 -6           # [deg]
    ros2 run xsarm_scripts go_to_joints --from above_block                 # from pick_place.yaml
    ros2 run xsarm_scripts go_to_joints                                    # start at home

Joint order: waist, shoulder, elbow, forearm_roll, wrist_angle, wrist_rotate. The arm goes
to its home pose first, then to the angles given. Every move goes through the arm
supervisor: a configuration that would hit the table or the arm itself, or is outside the
joint limits, is refused with the reason, and the arm stays where it is. So of the IK
solutions you found, try the one you expect to be feasible; if it is refused, try another.

After every move it prints the joint angles and T_base_ee, the pose of the gripper frame
(ee_gripper_link, between the fingers; at the home pose its x axis points forward along the
fingers and z up) in the base frame, computed from the joint angles commanded (forward
kinematics, what your own FK should give), and where the joints really are (the arm droops
a few mm below its command under gravity).

Commands (type, then Enter):
    g q1 q2 q3 q4 q5 q6     go to these joint angles (rad, or deg with --deg)
    j N +d / j N -d         turn joint N (1-6) by d deg, e.g. "j 5 -2";  j N+ / j N- one step
    x+ x- y+ y- z+ z-       move the gripper one step along the base axes, keeping its
    x 7   z -3              orientation (the supervisor's IK finds the joints); that many mm
    s 2                     step of x/y/z to 2 mm (default 5);   a 0.5   joint step 0.5 deg
    o  c                    open / close the gripper
    p                       print again
    save NAME               save the joint angles under NAME in pick_place.yaml
                            (above_block, at_block, above_bin, at_bin)
    home                    rise straight up to --safe-z if lower, then home
    q                       the same, then the sleep pose, and quit
"""

import argparse
import os
import re
import sys

import numpy as np

from xsarm_scripts.pick_place import DEFAULT_FILE, JOINTS, TEMPLATE

HELP = ('[g q1..q6, j N +d, x+/x-/y+/y-/z+/z- or "x 7", s N, a N, o/c, p, save NAME, home, '
        'q] ')
NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)'


def parse(command):
    """
    Return (kind, value) for a command line, or None if it is not understood.

    kinds: go (6 floats), joint ((index 0-5, delta or '+'/'-')), move ((axis 0-2, mm or
    '+'/'-')), step (mm), astep (deg), save (name), or the words o, c, p, home, q.
    """
    command = command.strip()
    low = command.lower()
    m = re.fullmatch(r'g((?:\s+' + NUMBER + r'){6})', low)
    if m:
        return 'go', [float(v) for v in m.group(1).split()]
    m = re.fullmatch(r'j\s*([1-6])\s*([+-])', low) or \
        re.fullmatch(r'j\s*([1-6])\s+(' + NUMBER + ')', low)
    if m:
        value = m.group(2)
        return 'joint', (int(m.group(1)) - 1, value if value in ('+', '-') else float(value))
    m = re.fullmatch(r'([xyz])\s*([+-])', low) or \
        re.fullmatch(r'([xyz])\s+(' + NUMBER + ')', low)
    if m:
        value = m.group(2)
        return 'move', ('xyz'.index(m.group(1)),
                        value if value in ('+', '-') else float(value))
    m = re.fullmatch(r'([sa])\s+(' + NUMBER + ')', low)
    if m and float(m.group(2)) > 0:
        return ('step' if m.group(1) == 's' else 'astep'), float(m.group(2))
    m = re.fullmatch(r'save\s+([A-Za-z_][A-Za-z0-9_]*)', command)
    if m:
        return 'save', m.group(1)
    if low in ('o', 'c', 'p', 'home', 'q', ''):
        return low, None
    return None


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
            comment = m.group(2) or ''
            lines[i] = f'{name}: {value}{comment}'
            break
    else:
        lines.append(f'{name}: {value}')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def format_T(T, indent='  '):
    return '\n'.join(indent + '[' + ', '.join(f'{v:+.4f}' for v in row) + ']' for row in T)


def main():
    parser = argparse.ArgumentParser(
        description='Go to joint angles, fine-tune, and print the gripper pose.')
    parser.add_argument('joints', nargs='*', type=float,
                        help='six joint angles: waist shoulder elbow forearm_roll wrist_angle '
                             'wrist_rotate')
    parser.add_argument('--deg', action='store_true', help='joint angles in degrees')
    parser.add_argument('--from', dest='from_name', metavar='NAME', default=None,
                        help='start from the angles saved under NAME in the pick-and-place file')
    parser.add_argument('--file', default=DEFAULT_FILE,
                        help='pick-and-place file for --from and save (default %(default)s)')
    parser.add_argument('--safe-z', type=float, default=0.20,
                        help='height [m] the gripper rises to, straight up, before going home '
                             '(default %(default)s)')
    parser.add_argument('--moving-time', type=float, default=3.0)
    parser.add_argument('--robot-model', default='vx300s')
    args = parser.parse_args()

    unit = np.pi / 180 if args.deg else 1.0
    start = None
    if args.joints:
        if len(args.joints) != len(JOINTS):
            sys.exit(f'Give {len(JOINTS)} joint angles ({", ".join(JOINTS)}), '
                     f'not {len(args.joints)}.')
        start = [q * unit for q in args.joints]
    elif args.from_name:
        import yaml
        try:
            with open(args.file) as f:
                saved = (yaml.safe_load(f) or {}).get(args.from_name)
        except FileNotFoundError:
            sys.exit(f'No file {args.file}.')
        if not isinstance(saved, list) or len(saved) != len(JOINTS):
            sys.exit(f'{args.file} has no {len(JOINTS)} joint angles under {args.from_name}.')
        start = [float(q) for q in saved]

    from interbotix_common_modules.common_robot.robot import robot_shutdown, robot_startup
    from interbotix_xs_modules.xs_robot import mr_descriptions as mrd
    from xsarm_scripts.supervisor import MotionRejected, SupervisedManipulator
    from xsarm_scripts.supervisor.ik import AnalyticIK

    fk = AnalyticIK(getattr(mrd, args.robot_model)).fk
    bot = SupervisedManipulator(robot_model=args.robot_model)
    robot_startup()
    log = bot.get_node().get_logger()
    step, angle_step = 5.0, 1.0  # [mm], [deg]

    def report():
        import time
        time.sleep(0.5)  # let the arm settle before reading where it is
        q = np.array(bot.arm.get_joint_commands(), float)
        T = fk(q)
        measured = bot.arm.get_ee_pose()[:3, 3]
        sag = (measured - T[:3, 3]) * 1000
        print('  joints [rad]: [' + ', '.join(f'{v:.4f}' for v in q) + ']')
        print('  joints [deg]: [' + ', '.join(f'{v:.1f}' for v in np.degrees(q)) + ']')
        print('  T_base_ee (from these joint angles) =')
        print(format_T(T, '    '))
        print(f'  the joints really are {sag[0]:+.1f}, {sag[1]:+.1f}, {sag[2]:+.1f} mm from it '
              '(x, y, z)')

    def joints_to(q, what):
        try:
            bot.arm.set_joint_positions(list(q), moving_time=args.moving_time)
        except MotionRejected as rejection:
            print(f'  {what} refused: {rejection}')
            return False
        report()
        return True

    def lift_and_home():
        T = fk(bot.arm.get_joint_commands())
        dz = args.safe_z - T[2, 3]
        if dz > 0.002 and T[2, 3] < args.safe_z:
            print(f'  rising {dz * 1000:.0f} mm straight up')
            try:
                bot.arm.set_ee_cartesian_trajectory(z=dz, moving_time=max(1.5, dz / 0.04))
            except MotionRejected as rejection:
                print(f'  straight up refused: {rejection}\n  not going home from here: '
                      'move the gripper up or away first')
                return False
        bot.arm.go_to_home_pose(moving_time=args.moving_time)
        report()
        return True

    try:
        bot.arm.go_to_home_pose(moving_time=args.moving_time)
        bot.gripper.release()
        if start is not None:
            print('Going to [' + ', '.join(f'{q:.4f}' for q in start) + '] rad')
            joints_to(start, 'the move')
        else:
            report()
        while True:
            command = parse(input(HELP))
            if command is None:
                print('  not understood')
                continue
            kind, value = command
            if kind == 'go':
                joints_to([v * unit for v in value], 'the move')
            elif kind == 'joint':
                index, delta = value
                if delta in ('+', '-'):
                    delta = angle_step if delta == '+' else -angle_step
                q = list(bot.arm.get_joint_commands())
                q[index] += np.radians(delta)
                joints_to(q, f'turning {JOINTS[index]}')
            elif kind == 'move':
                axis, amount = value
                if amount in ('+', '-'):
                    amount = step if amount == '+' else -step
                T = fk(bot.arm.get_joint_commands())
                T[axis, 3] += amount / 1000
                try:
                    bot.arm.set_ee_pose_matrix(T, moving_time=args.moving_time)
                except MotionRejected as rejection:
                    print(f'  refused: {rejection}')
                    continue
                report()
            elif kind == 'step':
                step = value
                print(f'  x/y/z step {step:g} mm')
            elif kind == 'astep':
                angle_step = value
                print(f'  joint step {angle_step:g} deg')
            elif kind == 'o':
                bot.gripper.release()
            elif kind == 'c':
                bot.gripper.grasp()
            elif kind == 'p':
                report()
            elif kind == 'save':
                save_pose(args.file, value, bot.arm.get_joint_commands())
                print(f'  saved under {value} in {args.file}')
            elif kind == 'home':
                lift_and_home()
            elif kind == 'q':
                if lift_and_home():
                    break
        bot.arm.go_to_sleep_pose(moving_time=args.moving_time)
    except MotionRejected as rejection:
        log.error(f'Stopped: {rejection}')
        sys.exit(1)
    except (KeyboardInterrupt, EOFError):
        print('\nStopped; the arm holds its position.')
    finally:
        robot_shutdown()


if __name__ == '__main__':
    main()
