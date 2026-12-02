#!/usr/bin/env python3

"""
Find where the camera is in the arm's base frame, from the AprilTag on the gripper.

Needs the driver and the camera running:

    ros2 launch xsarm_scripts arm.launch.py robot_model:=vx300s
    ros2 launch xsarm_scripts camera.launch.py
    ros2 run xsarm_scripts calibrate_camera

The arm's torque is switched off. One person HOLDS THE ARM and moves the gripper so that its tag
faces the camera; the other presses SPACE in the camera window to record a point. At each point
the tag's centre is measured twice: by the camera (in the camera frame) and by forward
kinematics from the joint angles (in the base frame). The camera pose is the rigid transform
that best maps the first set of points onto the second (least squares). Record 6 to 10 points
spread over the space where the blocks and the bin are, at different heights, not on one line.

Where the tag is on the arm: by default it is centred on the top face of the wrist-rotate
bracket, (-21.4, 0, 35.2) mm in `ee_arm_link` (the Interbotix tag mount, a plate on that face,
is `--tag-offset -0.017 0 0.04155`). For a tag stuck elsewhere give the link it is fixed to and
its centre in that link's frame (`--tag-link wrist_link --tag-offset X Y Z`), or let the
calibration estimate the offset (`--fit-offset`; turn the wrist a lot between the points, both
wrist joints by 45 deg or more, or the offset cannot be told from the camera's position).

Keys in the camera window: SPACE record a point, u undo the last one, d done, q quit without
saving. The result is printed and saved (default ~/pick_place_lab/camera_calibration.yaml).

`--refit FILE` recomputes a saved calibration without the arm or the camera, e.g. with another
tag size (the camera positions of the points scale with it) or tag offset:

    ros2 run xsarm_scripts calibrate_camera --refit ~/pick_place_lab/camera_calibration.yaml \
        --tag-size 0.0192
    ros2 run xsarm_scripts calibrate_camera --refit ~/pick_place_lab/camera_calibration.yaml \
        --drop 3          # without point 3 (numbered as in the report)

Points dropped are left out of the file written; renumbered points follow.
"""

import argparse
import datetime
import sys
import time

import cv2
import numpy as np

from xsarm_scripts.vision.tags import (
    CameraFeed, default_calibration_path, fit_rigid_transform, fit_scale, fit_with_offset,
    format_matrix, GRIPPER_TAG_SIZE, gripper_tag_id, rotation_spread, rpy_from_matrix,
    save_calibration, station_number, TAG_IN_EE_ARM_LINK)

WINDOW = 'calibrate_camera'
MIN_POINTS = 4
CAPTURE_TIME = 1.0       # [s] the tag and the joints are averaged over at least this long,
MAX_CAPTURE_TIME = 2.5   # [s] and at most this long, until TARGET_SIGHTINGS frames had the tag
TARGET_SIGHTINGS = 8
MIN_SIGHTINGS = 4        # frames with the tag needed for a point
MAX_TAG_SPREAD = 0.003   # [m] tag moved more than this across the view: arm not still (the
#                          distance along the view scatters by a few mm from frame to frame)
MAX_JOINT_SPREAD = 0.01  # [rad]
MIN_ROTATION_SPREAD = 0.25  # rotation_spread below which --fit-offset keeps the given offset
JOINTS = ['waist', 'shoulder', 'elbow', 'forearm_roll', 'wrist_angle', 'wrist_rotate']


def ask(prompt, interactive):
    if interactive:
        return input(prompt).strip().lower()
    print(prompt)
    return ''


class Calibration:
    def __init__(self, bot, feed, detector, tag_id, geometry, tag_link,
                 tag_offset=TAG_IN_EE_ARM_LINK, fit_offset=False):
        self.bot = bot
        self.feed = feed
        self.detector = detector
        self.tag_id = tag_id
        self.geometry = geometry
        self.tag_link = tag_link
        self.given_offset = np.asarray(tag_offset, float)
        self.offset = self.given_offset.copy()  # in use: given, or fitted
        self.fit_offset = fit_offset
        self.offset_fitted = False
        self.points = []  # dicts: camera, base, joints, link (4x4 pose of tag_link)
        self.fit = None   # (T_base_camera, residuals)

    def link_pose(self, joints):
        names = JOINTS if self.bot is None else self.bot.arm.group_info.joint_names
        return self.geometry.link_transforms(dict(zip(names, joints)))[self.tag_link]

    def record(self, show):
        """Average the tag and the joints over 1-2.5 s; return an error string or None."""
        seen, joints = [], []
        last = None
        start = time.monotonic()
        while True:
            elapsed = time.monotonic() - start
            if elapsed > MAX_CAPTURE_TIME or \
                    (elapsed > CAPTURE_TIME and len(seen) >= TARGET_SIGHTINGS):
                break
            image, stamp = self.feed.latest()
            joints.append(self.bot.arm.get_joint_positions())
            if stamp != last and image is not None:
                last = stamp
                found = self.detector.detect(image)
                if self.tag_id in found:
                    seen.append(found[self.tag_id][0][:3, 3])
                show(image, found)
            time.sleep(0.02)
        if len(seen) < MIN_SIGHTINGS:
            return (f'the tag (id {self.tag_id}) was seen in {len(seen)} frames only, in '
                    f'{MAX_CAPTURE_TIME:.1f} s; turn it more towards the camera')
        seen, joints = np.array(seen), np.array(joints)
        if np.ptp(seen[:, :2], axis=0).max() > MAX_TAG_SPREAD or \
                np.ptp(joints, axis=0).max() > MAX_JOINT_SPREAD:
            return 'the arm moved while recording; hold it still'
        q = joints.mean(axis=0)
        self.points.append({'camera': seen.mean(axis=0), 'joints': q, 'link': self.link_pose(q)})
        self.refit()
        return None

    def refit(self):
        cam = np.array([p['camera'] for p in self.points])
        links = [p['link'] for p in self.points]
        self.offset, self.offset_fitted = self.given_offset.copy(), False
        if self.fit_offset and len(self.points) >= 5 and \
                rotation_spread(links) >= MIN_ROTATION_SPREAD:
            _, _, self.offset = fit_with_offset(cam, links, self.given_offset)
            self.offset_fitted = True
        for p in self.points:
            p['base'] = p['link'][:3, :3] @ self.offset + p['link'][:3, 3]
        if len(self.points) < 3:
            self.fit = None
            return
        self.fit = fit_rigid_transform(cam, np.array([p['base'] for p in self.points]))

    def spread(self):
        """Second largest standard deviation of the points [m]: small when they lie on a line."""
        base = np.array([p['base'] for p in self.points])
        return np.linalg.svd(base - base.mean(axis=0), compute_uv=False)[1] / np.sqrt(len(base))

    def summary_lines(self):
        lines = [f'points: {len(self.points)}']
        if self.fit is not None:
            errors = np.linalg.norm(self.fit[1], axis=1) * 1000
            lines.append(f'fit error: rms {np.sqrt((errors ** 2).mean()):.1f} mm, '
                         f'max {errors.max():.1f} mm')
        return lines


def report(cal, tag_size, station, out):
    T, residuals = cal.fit
    errors = np.linalg.norm(residuals, axis=1) * 1000
    rms = float(np.sqrt((errors ** 2).mean()))
    roll, pitch, yaw = np.degrees(rpy_from_matrix(T[:3, :3]))
    print('\nPoints (tag centre)          camera frame [m]               base frame [m]        '
          '  error [mm]')
    for i, (p, e) in enumerate(zip(cal.points, errors)):
        c, b = p['camera'], p['base']
        print(f'  {i + 1:2d}  ({c[0]:+.3f}, {c[1]:+.3f}, {c[2]:+.3f})'
              f'   ({b[0]:+.3f}, {b[1]:+.3f}, {b[2]:+.3f})   {e:5.1f}')
    print(f'\nFit error: rms {rms:.1f} mm, max {errors.max():.1f} mm over {len(errors)} points')
    print('\nPose of the camera in the base frame, T_base_camera '
          '(camera_color_optical_frame in vx300s/base_link):')
    print(format_matrix(T))
    print(f'  position  x = {T[0, 3]:+.3f}, y = {T[1, 3]:+.3f}, z = {T[2, 3]:+.3f} m')
    print(f'  roll = {roll:+.1f}, pitch = {pitch:+.1f}, yaw = {yaw:+.1f} deg '
          '(R = Rz(yaw) Ry(pitch) Rx(roll))')
    cam = np.array([p['camera'] for p in cal.points])
    base = np.array([p['base'] for p in cal.points])
    scale = fit_scale(cam, base)
    depth = np.ptp(cam[:, 2])
    print(f'\nScale check: best scale {scale:.3f} (1 is ideal); tag size '
          f'{tag_size * 1000:.1f} mm, effective {scale * tag_size * 1000:.1f} mm')
    if abs(scale - 1) > 0.015 and depth > 0.1:
        print(f'WARNING: the camera sees distances {abs(scale - 1) * 100:.1f} % too '
              f'{"long" if scale < 1 else "short"}. Measure the black square of the tag; if it '
              f'is right, rerun with --tag-size {scale * tag_size:.4f}.')
    if cal.spread() < 0.03:
        print('WARNING: the points lie almost on a line; the rotation about that line is poorly '
              'determined. Add points away from it.')
    worst = int(errors.argmax()) + 1
    if errors.max() > 10:
        print(f'WARNING: point {worst} is off by {errors.max():.0f} mm; consider undoing it.')
    if len(errors) > MIN_POINTS and errors.max() > 2 * rms:
        print(f'Point {worst} has the largest error ({errors.max():.1f} mm, rms {rms:.1f}); to '
              f'leave it out: calibrate_camera --refit {out} --drop {worst}')
    spread = rotation_spread([p['link'] for p in cal.points])
    o = cal.offset * 1000
    print(f'\nTag centre in {cal.tag_link}: ({o[0]:+.1f}, {o[1]:+.1f}, {o[2]:+.1f}) mm, '
          + ('fitted' if cal.offset_fitted else 'as given'))
    if cal.fit_offset and not cal.offset_fitted:
        print(f'WARNING: --fit-offset needs at least 5 points with the wrist turned more '
              f'(rotation spread {spread:.2f}, needs {MIN_ROTATION_SPREAD}); the offset given '
              'was used.')
    save_calibration(out, {
        'station': station,
        'date': datetime.datetime.now().isoformat(timespec='seconds'),
        'parent_frame': 'vx300s/base_link',
        'child_frame': 'camera_color_optical_frame',
        'tag_id': cal.tag_id,
        'tag_size': tag_size,
        'tag_link': cal.tag_link,
        'tag_offset': [round(float(v), 5) for v in cal.offset],
        'tag_offset_fitted': cal.offset_fitted,
        'rotation_spread': round(spread, 3),
        'T_base_camera': [[round(float(v), 6) for v in row] for row in T],
        'position': [round(float(v), 4) for v in T[:3, 3]],
        'rpy_deg': [round(float(v), 2) for v in (roll, pitch, yaw)],
        'rms_error_mm': round(rms, 2),
        'scale': round(scale, 4),
        'max_error_mm': round(float(errors.max()), 2),
        'points': [{'camera': [round(float(v), 5) for v in p['camera']],
                    'base': [round(float(v), 5) for v in p['base']],
                    'joints': [round(float(v), 4) for v in p['joints']]} for p in cal.points],
    })
    print(f'\nSaved to {out}')


def refit(args):
    """Recompute a saved calibration with other tag size / offset options."""
    import yaml
    from xsarm_scripts.supervisor.geometry import generate_urdf, RobotGeometry

    with open(args.refit) as f:
        saved = yaml.safe_load(f)
    old_size = float(saved['tag_size'])
    factor = args.tag_size / old_size
    link = args.tag_link if '/' in args.tag_link else f'{args.robot_model}/{args.tag_link}'
    if args.tag_offset is not None:
        offset = args.tag_offset
    elif link == saved.get('tag_link') and 'tag_offset' in saved and not args.fit_offset:
        offset = saved['tag_offset']
    else:
        offset = TAG_IN_EE_ARM_LINK
    geometry = RobotGeometry(generate_urdf(args.robot_model, args.robot_model))
    cal = Calibration(None, None, None, saved['tag_id'], geometry, link, offset, args.fit_offset)
    drop = set(args.drop or [])
    bad = sorted(i for i in drop if not 1 <= i <= len(saved['points']))
    if bad:
        sys.exit(f'--drop {bad}: the file has points 1 to {len(saved["points"])}')
    if len(saved['points']) - len(drop) < MIN_POINTS:
        sys.exit(f'--drop would leave fewer than {MIN_POINTS} points')
    for i, p in enumerate(saved['points'], 1):
        if i in drop:
            continue
        q = np.array(p['joints'], float)
        cal.points.append({'camera': np.array(p['camera'], float) * factor, 'joints': q,
                           'link': cal.link_pose(q)})
    cal.refit()
    print(f'Refit of {args.refit} ({saved.get("date")}, {len(cal.points)} points): tag size '
          f'{old_size * 1000:.2f} -> {args.tag_size * 1000:.2f} mm'
          + (f', points {sorted(drop)} dropped (the rest renumbered)' if drop else ''))
    report(cal, args.tag_size, saved.get('station'), args.out)


def main():
    parser = argparse.ArgumentParser(
        description='Find the camera pose in the base frame from the AprilTag on the gripper.')
    parser.add_argument('--station', type=int, default=None,
                        help='station number (default $XSARM_STATION, else 1); the gripper tag '
                             'is id 10 x station')
    parser.add_argument('--tag-id', type=int, default=None, help='override the gripper tag id')
    parser.add_argument('--tag-size', type=float, default=GRIPPER_TAG_SIZE,
                        help='edge of the black square [m] (default %(default)s)')
    parser.add_argument('--out', default=default_calibration_path(),
                        help='where to save the result (default %(default)s)')
    parser.add_argument('--tag-link', default='ee_arm_link',
                        help='link the gripper tag is fixed to (default %(default)s; a tag on '
                             'the wrist-rotate motor body is on wrist_link)')
    parser.add_argument('--tag-offset', type=float, nargs=3, metavar=('X', 'Y', 'Z'),
                        default=None,
                        help='tag centre in the frame of --tag-link [m] (default: centred on '
                             'the top face of the wrist-rotate bracket, -0.0214 0 0.0352 in '
                             'ee_arm_link; the Interbotix tag mount is -0.017 0 0.04155)')
    parser.add_argument('--fit-offset', action='store_true',
                        help='estimate the tag offset too (turn the wrist a lot between points)')
    parser.add_argument('--refit', metavar='FILE', default=None,
                        help='recompute a saved calibration (no arm or camera needed) with the '
                             'tag size and offset given; saved to --out')
    parser.add_argument('--drop', type=int, nargs='+', metavar='N', default=None,
                        help='with --refit: leave out these points (numbers as in the report)')
    parser.add_argument('--robot-model', default='vx300s')
    parser.add_argument('--keep-torque', action='store_true',
                        help='do not switch the torque off (the arm is moved some other way, '
                             'e.g. with joint_gui)')
    args = parser.parse_args()

    # imported here so that --help works without ROS sourced
    from interbotix_common_modules.common_robot.robot import robot_shutdown, robot_startup
    from xsarm_scripts import hand_guide
    from xsarm_scripts.supervisor import SupervisedManipulator
    from xsarm_scripts.supervisor.geometry import generate_urdf, RobotGeometry

    if args.drop and not args.refit:
        parser.error('--drop needs --refit FILE')
    if args.refit:
        refit(args)
        return
    interactive = sys.stdin.isatty()
    station = station_number(args.station)
    tag_id = args.tag_id if args.tag_id is not None else gripper_tag_id(station)
    print(f'Station {station}: gripper tag id {tag_id}, {args.tag_size * 1000:.0f} mm')

    bot = SupervisedManipulator(robot_model=args.robot_model, work_envelope=None)
    robot_startup()
    feed = CameraFeed('calibrate_camera_camera')
    released = False
    try:
        if not feed.wait_ready():
            sys.exit('No image from the camera. Is `ros2 launch xsarm_scripts camera.launch.py` '
                     'running (and on the same ROS_DOMAIN_ID)?')
        detector = feed.detector({tag_id: args.tag_size})
        geometry = RobotGeometry(generate_urdf(args.robot_model, args.robot_model))
        if args.tag_offset is None and args.tag_link != 'ee_arm_link' and not args.fit_offset:
            sys.exit('Give --tag-offset (or --fit-offset) for a tag on another link.')
        offset = TAG_IN_EE_ARM_LINK if args.tag_offset is None else args.tag_offset
        cal = Calibration(bot, feed, detector, tag_id, geometry,
                          f'{args.robot_model}/{args.tag_link}', offset, args.fit_offset)

        if not args.keep_torque:
            if ask('\nHOLD THE ARM by the forearm and the gripper: it drops when the torque goes '
                   'off.\nEnter to switch the torque off, q to cancel: ', interactive) == 'q':
                return
            hand_guide.release(bot)
            released = True
        print('\nMove the gripper so that its tag faces the camera and hold it still. In the '
              'camera window: SPACE record, u undo, d done, q quit.')

        message = ''

        def show(image, found):
            canvas = image.copy()
            detector.draw(canvas, found)
            lines = cal.summary_lines() + ([message] if message else [])
            if tag_id not in found:
                lines.append(f'tag {tag_id} NOT SEEN')
            for i, line in enumerate(lines):
                y = 25 + 22 * i
                cv2.putText(canvas, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
                cv2.putText(canvas, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 255, 0) if 'NOT' not in line else (0, 0, 255), 1)
            cv2.imshow(WINDOW, canvas)
            return cv2.waitKey(1) & 0xFF

        done = False
        last = None
        while not done:
            image, stamp = feed.latest()
            if stamp == last:
                key = cv2.waitKey(10) & 0xFF
            else:
                last = stamp
                key = show(image, detector.detect(image))
            if key in (ord(' '), 13):
                message = 'recording, hold still...'
                problem = cal.record(show)
                if problem:
                    message = f'not recorded: {problem}'
                    print('  ' + message)
                else:
                    p = cal.points[-1]
                    message = f'recorded point {len(cal.points)}'
                    print(f'  point {len(cal.points)}: camera ({p["camera"][0]:+.3f}, '
                          f'{p["camera"][1]:+.3f}, {p["camera"][2]:+.3f}) m, base '
                          f'({p["base"][0]:+.3f}, {p["base"][1]:+.3f}, {p["base"][2]:+.3f}) m'
                          + ('' if cal.fit is None else '   ' + cal.summary_lines()[1]))
            elif key == ord('u') and cal.points:
                cal.points.pop()
                cal.refit()
                message = f'removed point {len(cal.points) + 1}'
                print('  ' + message)
            elif key == ord('d'):
                if len(cal.points) < MIN_POINTS:
                    message = f'need at least {MIN_POINTS} points'
                else:
                    done = True
            elif key == ord('q'):
                print('Quit; nothing saved.')
                break
        cv2.destroyAllWindows()
        if released:
            ask('\nBring the arm to a pose it can hold, clear of everything (the sleep pose is '
                'best).\nEnter to switch the torque back on, then let go: ', interactive)
        if done:
            report(cal, args.tag_size, station, args.out)
    finally:
        if released:
            hand_guide.hold_here(bot)
        feed.shutdown()
        robot_shutdown()


if __name__ == '__main__':
    main()
