#!/usr/bin/env python3

"""
Measure the pose of the blocks' AprilTags in the camera frame.

Needs the camera running (the arm is not used):

    ros2 launch xsarm_scripts camera.launch.py
    ros2 run xsarm_scripts find_object

The camera window shows every block tag of this station (ids 10 x station + 1 to + 9) with its
axes: x red, y green, z blue (z out of the printed face, so up for a block on the table).
Press SPACE in the window to print the poses, averaged over one second; q to quit.
`--once` prints one measurement without a window.

The pose is printed in the camera frame (camera_color_optical_frame: x right in the image,
y down, z along the view): the position of the tag's centre p_camera [m] and the rotation
matrix R_camera_tag, whose columns are the tag's x, y, z axes. Converting them to the arm's
base frame with the camera calibration is your job: p_base = R_base_camera p_camera +
t_base_camera.
"""

import argparse
import sys
import time

import cv2
import numpy as np

from xsarm_scripts.vision.tags import (
    BLOCK_TAG_SIZE, block_tag_ids, CameraFeed, default_calibration_path, format_matrix,
    load_calibration, mean_pose, station_number)

WINDOW = 'find_object'


def measure(feed, detector, ids, duration=1.0):
    """Average the pose of each tag in `ids` over `duration`; return id -> (T, frames seen)."""
    seen = {}
    last = None
    end = time.monotonic() + duration
    while time.monotonic() < end:
        image, stamp = feed.latest()
        if stamp != last and image is not None:
            last = stamp
            for tag_id, (T, _) in detector.detect(image).items():
                if tag_id in ids:
                    seen.setdefault(tag_id, []).append(T)
        time.sleep(0.01)
    return {tag_id: (mean_pose(poses), len(poses)) for tag_id, poses in sorted(seen.items())}


def print_measurement(result, T_base_camera=None):
    if not result:
        print('No block tag seen.')
        return
    for tag_id, (T, frames) in result.items():
        p = T[:3, 3]
        print(f'\nBlock tag {tag_id} (seen in {frames} frames), camera frame:')
        print(f'  p_camera = [{p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f}] m')
        print('  R_camera_tag =')
        print(format_matrix(T[:3, :3], indent='    '))
        if T_base_camera is not None:
            Tb = T_base_camera @ T
            x_axis = Tb[:3, 0]
            print('  [instructor check] base frame: p_base = '
                  f'[{Tb[0, 3]:+.4f}, {Tb[1, 3]:+.4f}, {Tb[2, 3]:+.4f}] m, tag x axis at '
                  f'{np.degrees(np.arctan2(x_axis[1], x_axis[0])):+.1f} deg about base z')


def main():
    parser = argparse.ArgumentParser(
        description='Print the pose of the block tags in the camera frame.')
    parser.add_argument('--station', type=int, default=None,
                        help='station number (default $XSARM_STATION, else 1)')
    parser.add_argument('--tag-size', type=float, default=BLOCK_TAG_SIZE,
                        help='edge of the black square [m] (default %(default)s)')
    parser.add_argument('--once', action='store_true',
                        help='print one measurement and exit, without a window')
    parser.add_argument('--base', nargs='?', const=default_calibration_path(), default=None,
                        metavar='CALIBRATION',
                        help='also print the pose in the base frame using a calibration file '
                             '(for checking students\' results)')
    args = parser.parse_args()

    station = station_number(args.station)
    ids = block_tag_ids(station)
    T_base_camera = load_calibration(args.base) if args.base else None
    print(f'Station {station}: block tags {ids[0]} to {ids[-1]}, {args.tag_size * 1000:.0f} mm')

    import rclpy
    feed = CameraFeed('find_object')
    try:
        if not feed.wait_ready():
            sys.exit('No image from the camera. Is `ros2 launch xsarm_scripts camera.launch.py` '
                     'running (and on the same ROS_DOMAIN_ID)?')
        detector = feed.detector({i: args.tag_size for i in ids})
        if args.once:
            print_measurement(measure(feed, detector, ids), T_base_camera)
            return
        print('In the camera window: SPACE print the poses, q quit.')
        last = None
        while True:
            image, stamp = feed.latest()
            key = cv2.waitKey(10) & 0xFF
            if stamp != last:
                last = stamp
                canvas = image.copy()
                found = {i: d for i, d in detector.detect(image).items() if i in ids}
                labels = {i: f'{i}: ({T[0, 3]:+.3f}, {T[1, 3]:+.3f}, {T[2, 3]:+.3f})'
                          for i, (T, _) in found.items()}
                detector.draw(canvas, found, labels)
                cv2.imshow(WINDOW, canvas)
            if key in (ord(' '), 13):
                print_measurement(measure(feed, detector, ids), T_base_camera)
            elif key == ord('q'):
                break
        cv2.destroyAllWindows()
    finally:
        feed.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
