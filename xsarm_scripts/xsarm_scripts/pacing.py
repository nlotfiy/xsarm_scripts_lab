"""
Moving times that grow with the size of a move, so that large moves (home, sleep, a swing of
the waist to the bin) are slow, while small fine-tuning steps keep their short time.
"""

PACE = 0.5  # [rad/s] average speed of the joint that moves the most


def paced_time(current, target, minimum, pace=PACE):
    """Moving time [s] for a joint move: at least `minimum`, slower if it is large."""
    travel = max(abs(float(t) - float(c)) for c, t in zip(current, target))
    return max(float(minimum), travel / pace)


def go_joints(bot, target, minimum):
    """Joint move at a paced speed (through the supervisor)."""
    target = [float(q) for q in target]
    bot.arm.set_joint_positions(
        target, moving_time=paced_time(bot.arm.get_joint_commands(), target, minimum))


def go_home(bot, minimum):
    """Home pose (all joints 0) at a paced speed."""
    current = bot.arm.get_joint_commands()
    bot.arm.go_to_home_pose(moving_time=paced_time(current, [0.0] * len(current), minimum))


def go_sleep(bot, minimum):
    """Sleep pose (from the home pose) at a paced speed."""
    sleep = bot.arm.group_info.joint_sleep_positions
    bot.arm.go_to_sleep_pose(
        moving_time=paced_time(bot.arm.get_joint_commands(), sleep, minimum))
