#!/usr/bin/env python3

import argparse
import signal
import sys

from interbotix_common_modules.common_robot.robot import robot_shutdown, robot_startup
import numpy as np
from rclpy.utilities import remove_ros_args
from xsarm_scripts.supervisor import MotionRejected, SupervisedManipulator

"""
The motion sequence of the Interbotix bartender demo, sent through the supervisor, in a loop.

The moves are those of interbotix_xsarm_control/demos/bartender.py, changed in two places so
that the supervisor accepts them on the vx300s:

- the arm goes home first, since it may leave the sleep pose only for home (SUP_SLEEP_EXIT);
- the pick and place descents stop at z = 0.08 m instead of 0.04 m. The stock pick pose leaves
  about 21 mm between gripper and table, inside the 25 mm table margin (SUP_TABLE_CLEARANCE).

Each cycle picks the cup at waist +90 deg, pours at -90 deg, puts it back where it was and
returns home, so the cycles can follow each other. The arm goes to sleep after the last one.

Run it on the arm (driver up) with:

    ros2 run xsarm_scripts bartender_supervised              # until Ctrl+C
    ros2 run xsarm_scripts bartender_supervised --cycles 3

Ctrl+C once: the current cycle finishes, then the arm goes home and to sleep. Ctrl+C again:
the script stops at once and the arm holds where it is. Neither replaces the e-stop.
"""


# Height of the descent to the pick and place poses, from z = 0.2 m (stock demo: 0.16 m)
DESCENT = 0.12


class StopRequest:
    """First Ctrl+C asks to stop after the current cycle; the second stops at once."""

    def __init__(self, logger):
        self.logger = logger
        self.requested = False

    def __call__(self, signum, frame):
        if self.requested:
            raise KeyboardInterrupt
        self.requested = True
        self.logger.warn('Ctrl+C: finishing this cycle, then home and sleep '
                         '(Ctrl+C again to stop at once)')


def cycle(bot):
    bot.arm.set_ee_pose_components(x=0.3, z=0.2)
    bot.arm.set_single_joint_position(joint_name='waist', position=np.pi/2.0)
    bot.gripper.release()
    bot.arm.set_ee_cartesian_trajectory(x=0.1, z=-DESCENT)
    bot.gripper.grasp()
    bot.arm.set_ee_cartesian_trajectory(x=-0.1, z=DESCENT)
    bot.arm.set_single_joint_position(joint_name='waist', position=-np.pi/2.0)
    bot.arm.set_ee_cartesian_trajectory(pitch=1.5)
    bot.arm.set_ee_cartesian_trajectory(pitch=-1.5)
    bot.arm.set_single_joint_position(joint_name='waist', position=np.pi/2.0)
    bot.arm.set_ee_cartesian_trajectory(x=0.1, z=-DESCENT)
    bot.gripper.release()
    bot.arm.set_ee_cartesian_trajectory(x=-0.1, z=DESCENT)
    bot.arm.go_to_home_pose()


def run(bot, cycles=1, stop=None):
    """Run `cycles` cycles (0: until `stop.requested`), then go to sleep."""
    logger = bot.get_node().get_logger()
    bot.arm.go_to_home_pose()
    done = 0
    while (cycles == 0 or done < cycles) and not (stop and stop.requested):
        logger.info(f'Cycle {done + 1}' + (f' of {cycles}' if cycles else ''))
        cycle(bot)
        done += 1
    logger.info(f'{done} cycle(s) done, going to sleep')
    bot.arm.go_to_sleep_pose()


def main():
    parser = argparse.ArgumentParser(description='Supervised bartender demo, in a loop.')
    parser.add_argument('--cycles', type=int, default=0,
                        help='number of cycles (default 0: until Ctrl+C)')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])

    bot = SupervisedManipulator(robot_model='vx300s')
    robot_startup()
    logger = bot.get_node().get_logger()
    # Replaces rclpy's handler, which would shut the node down mid-move
    stop = StopRequest(logger)
    signal.signal(signal.SIGINT, stop)
    try:
        run(bot, args.cycles, stop)
    except MotionRejected as rejection:
        logger.error(f'Stopped: {rejection}')
        sys.exit(1)
    except KeyboardInterrupt:
        logger.error('Stopped by second Ctrl+C; the arm holds where it is')
        sys.exit(130)
    finally:
        robot_shutdown()


if __name__ == '__main__':
    main()
