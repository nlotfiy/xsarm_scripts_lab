#!/usr/bin/env python3

"""
Detect the AprilTag on each block and print the homogeneous transformation from the block
(its tag) to the camera, T_camera_block.

Needs the camera running (the arm is not used):

    ros2 launch xsarm_scripts camera.launch.py
    ros2 run xsarm_scripts find_block              # window, a print every second
    ros2 run xsarm_scripts find_block --no-show    # the same without the window
    ros2 run xsarm_scripts find_block --once       # one measurement, no window

Every second it prints T_camera_block of each block tag seen, averaged over that second. Stop
it with q in the window or Ctrl+C: it then prints, for each block, T_camera_block averaged
over the whole run and how much the position scattered, so hold the block still while it
runs. The window shows the tags with their axes: x red, y green, z blue.

T_camera_block maps a point given in the block frame to the camera frame:
p_camera = T_camera_block p_block (homogeneous coordinates).

    block frame:  origin at the centre of the tag (the middle of the block's top face),
                  x right and y up when the tag is read upright, z out of the printed face
                  (up for a block on the table)
    camera frame: camera_color_optical_frame, x right in the image, y down, z along the view

The block's centre is half the block height below the origin: p_block = (0, 0, -h/2). With
the camera calibration, T_base_block = T_base_camera T_camera_block.
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

from xsarm_scripts.vision.tags import (
    BLOCK_TAG_SIZE, block_tag_ids, CameraFeed, format_matrix, mean_pose, station_number)

WINDOW = 'find_block'
PERIOD = 1.0  # [s]


def print_transform(tag_id, poses, title):
    T = mean_pose(poses)
    print(f'\nBlock tag {tag_id}, {title} ({len(poses)} frames, '
          f'{np.linalg.norm(T[:3, 3]):.3f} m from the camera)\nT_camera_block =')
    print(format_matrix(T), flush=True)
    return T


def print_summary(run):
    if not run:
        print('\nNo block tag was seen.', flush=True)
        return
    print('\n=== Average over the whole run ===')
    for tag_id, poses in sorted(run.items()):
        print_transform(tag_id, poses, 'whole run')
        spread = np.asarray(poses)[:, :3, 3].std(axis=0) * 1000
        print(f'  position scatter (std): x {spread[0]:.1f}, y {spread[1]:.1f}, '
              f'z {spread[2]:.1f} mm' + ('  (did the block move?)' if spread.max() > 5 else ''),
              flush=True)


def main():
    parser = argparse.ArgumentParser(
        description='Print the homogeneous transformation from each block to the camera.')
    parser.add_argument('--station', type=int, default=None,
                        help='station number (default $XSARM_STATION, else 1)')
    parser.add_argument('--tag-size', type=float, default=BLOCK_TAG_SIZE,
                        help='edge of the black square [m] (default %(default)s)')
    parser.add_argument('--no-show', dest='show', action='store_false',
                        help='no camera window')
    parser.add_argument('--once', action='store_true',
                        help='print one measurement (one second) and exit, without a window')
    args = parser.parse_args()
    show = args.show and not args.once
    if show and not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
        print('No display: running without the window.')
        show = False

    station = station_number(args.station)
    ids = block_tag_ids(station)
    print(f'Station {station}: block tags {ids[0]} to {ids[-1]}, {args.tag_size * 1000:.0f} mm')

    import rclpy
    feed = CameraFeed('find_block')
    run = {}     # tag id -> all poses of the run
    second = {}  # tag id -> poses since the last print
    try:
        if not feed.wait_ready():
            sys.exit('No image from the camera. Is `ros2 launch xsarm_scripts camera.launch.py` '
                     'running (and on the same ROS_DOMAIN_ID)?')
        detector = feed.detector({i: args.tag_size for i in ids})
        print('Stop with ' + ('q in the window or ' if show else '') + 'Ctrl+C.' if not args.once
              else 'Measuring for one second.', flush=True)
        last = None
        next_print = time.monotonic() + PERIOD
        while True:
            image, stamp = feed.latest()
            if stamp != last and image is not None:
                last = stamp
                found = {i: d for i, d in detector.detect(image).items() if i in ids}
                for tag_id, (T, _) in found.items():
                    second.setdefault(tag_id, []).append(T)
                if show:
                    canvas = image.copy()
                    detector.draw(canvas, found, {i: str(i) for i in found})
                    cv2.imshow(WINDOW, canvas)
            if show:
                if cv2.waitKey(5) & 0xFF == ord('q'):
                    break
            else:
                time.sleep(0.005)
            if time.monotonic() >= next_print:
                next_print += PERIOD
                print(f'\n--- {time.strftime("%H:%M:%S")} ---')
                if not second:
                    print('No block tag seen.', flush=True)
                for tag_id, poses in sorted(second.items()):
                    print_transform(tag_id, poses, 'last second')
                    run.setdefault(tag_id, []).extend(poses)
                second = {}
                if args.once:
                    return
    except KeyboardInterrupt:
        pass
    finally:
        for tag_id, poses in second.items():  # the part of a second before the stop
            run.setdefault(tag_id, []).extend(poses)
        if show:
            cv2.destroyAllWindows()
        feed.shutdown()
        if rclpy.ok():
            rclpy.shutdown()
    print_summary(run)


if __name__ == '__main__':
    main()
