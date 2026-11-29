"""
Switch the arm's torque off for hand guiding, and back on without a jump.

The motors keep their last goal position while the torque is off. Switching the torque back
on could therefore pull the arm back to where it was before it was released, so `hold_here`
first writes the measured position as the goal and only then switches the torque on.
"""

import time


def release(bot):
    """Switch the arm group's torque off (the gripper keeps its torque). The arm drops."""
    bot._bot.core.robot_torque_enable('group', 'arm', False)


def hold_here(bot):
    """Make the measured position the goal, switch the torque on, and resync the supervisor."""
    core = bot._bot.core
    measured = [float(q) for q in bot.arm.get_joint_positions()]
    core.robot_write_commands('arm', measured)
    time.sleep(0.2)
    core.robot_torque_enable('group', 'arm', True)
    time.sleep(0.5)
    bot.arm.capture_joint_positions()
