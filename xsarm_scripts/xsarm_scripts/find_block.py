#!/usr/bin/env python3

"""
Detect the AprilTag on each block and print the homogeneous transformation from the block
(its tag) to the camera, T_camera_block.

Needs the camera running (the arm is not used):

    ros2 launch xsarm_scripts camera.launch.py
    ros2 run xsarm_scripts find_block            # prints every second, Ctrl+C stops
    ros2 run xsarm_scripts find_block --once     # one measurement
    ros2 run xsarm_scripts find_block --show     # also a camera window with the tag axes

Each print is the pose averaged over one second. T_camera_block maps a point given in the
block frame to the camera frame: p_camera = T_camera_block p_block (homogeneous coordinates).

    block frame:  origin at the centre of the tag (the middle of the block's top face),
                  x right and y up when the tag is read upright, z out of the printed face
                  (up for a block on the table)
    camera frame: camera_color_optical_frame, x right in the image, y down, z along the view

The block's centre is half the block height below the origin: p_block = (0, 0, -h/2). With
the camera calibration, T_base_block = T_base_camera T_camera_block.
"""

import argparse
import sys

import cv2
import numpy as np

from xsarm_scripts.find_object import measure
from xsarm_scripts.vision.tags import (
    BLOCK_TAG_SIZE, block_tag_ids, CameraFeed, format_matrix, station_number)

WINDOW = 'find_block'


def print_transforms(result):
    if not result:
        print('No block tag seen.', flush=True)
        return
    for tag_id, (T, frames) in result.items():
        print(f'\nBlock tag {tag_id} (seen in {frames} frames, {np.linalg.norm(T[:3, 3]):.3f} m '
              'from the camera)\nT_camera_block =')
        print(format_matrix(T), flush=True)


def main():
    parser = argparse.ArgumentParser(
        description='Print the homogeneous transformation from each block to the camera.')
    parser.add_argument('--station', type=int, default=None,
                        help='station number (default $XSARM_STATION, else 1)')
    parser.add_argument('--tag-size', type=float, default=BLOCK_TAG_SIZE,
                        help='edge of the black square [m] (default %(default)s)')
    parser.add_argument('--once', action='store_true', help='print one measurement and exit')
    parser.add_argument('--show', action='store_true',
                        help='show the camera image with the tags\' axes (x red, y green, '
                             'z blue)')
    args = parser.parse_args()

    station = station_number(args.station)
    ids = block_tag_ids(station)
    print(f'Station {station}: block tags {ids[0]} to {ids[-1]}, {args.tag_size * 1000:.0f} mm')

    import rclpy
    feed = CameraFeed('find_block')
    try:
        if not feed.wait_ready():
            sys.exit('No image from the camera. Is `ros2 launch xsarm_scripts camera.launch.py` '
                     'running (and on the same ROS_DOMAIN_ID)?')
        detector = feed.detector({i: args.tag_size for i in ids})
        while True:
            result = measure(feed, detector, ids)
            print_transforms(result)
            if args.show:
                image, _ = feed.latest()
                canvas = image.copy()
                found = {i: d for i, d in detector.detect(image).items() if i in ids}
                detector.draw(canvas, found, {i: str(i) for i in found})
                cv2.imshow(WINDOW, canvas)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            if args.once:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if args.show:
            cv2.destroyAllWindows()
        feed.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
