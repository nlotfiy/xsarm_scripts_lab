"""
Station camera (RealSense D455): colour stream only, for AprilTag detection.

    ros2 launch xsarm_scripts camera.launch.py
    ros2 launch xsarm_scripts camera.launch.py color_profile:=640x480x30

Publishes /camera/camera/color/image_raw and /camera/camera/color/camera_info (frame
camera_color_optical_frame). 1280x720 keeps the 20 mm gripper tag large enough in the image;
depth and the IMU are off, which also keeps the camera working on a USB 2 link.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('color_profile', default_value='1280x720x15',
                              description='WIDTHxHEIGHTxFPS of the colour stream'),
        DeclareLaunchArgument('serial_no', default_value="''",
                              description='camera serial number, if several are connected'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([
                FindPackageShare('realsense2_camera'), 'launch', 'rs_launch.py'])),
            launch_arguments={
                'rgb_camera.color_profile': LaunchConfiguration('color_profile'),
                'serial_no': LaunchConfiguration('serial_no'),
                'enable_color': 'true',
                'enable_depth': 'false',
                'enable_infra1': 'false',
                'enable_infra2': 'false',
                'enable_gyro': 'false',
                'enable_accel': 'false',
                'align_depth.enable': 'false',
                'pointcloud.enable': 'false',
            }.items(),
        ),
    ])
