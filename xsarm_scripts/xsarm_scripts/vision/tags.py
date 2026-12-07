"""
AprilTag detection on the station camera, shared by `calibrate_camera` and `find_object`.

Tags are family tag36h11. Station N uses ID 10*N for the tag on the gripper and IDs 10*N+1 to
10*N+9 for the blocks (station 1: gripper 10, blocks 11, 12, ...).

Tag frame (drawn on the camera window as red x, green y, blue z): origin at the centre of the
tag, x to the right and y up when the tag is read upright, z out of the printed face (towards
the camera). For a block lying on the table, z of its tag points up.

Camera frame (`camera_color_optical_frame`): origin at the colour lens, x to the right of the
image, y down the image, z along the viewing direction.
"""

import os
import threading
import time

import cv2
import numpy as np
import yaml

FAMILY = 'tag36h11'
GRIPPER_TAG_SIZE = 0.020  # [m] edge of the black square
BLOCK_TAG_SIZE = 0.045  # block tags printed 2026-12-07 on 65x65x75 mm blocks (was 0.025)
IMAGE_TOPIC = '/camera/camera/color/image_raw'
INFO_TOPIC = '/camera/camera/color/camera_info'

# centre of the gripper tag in ee_arm_link (calibrate_camera --tag-link, --tag-offset,
# --fit-offset for other places). The lab stations stick the tag on the top face of the
# wrist-rotate bracket (gripper_link, turns with joint 6): that face is at z = +35.2 mm and
# x = -42.8..0 mm in ee_arm_link (link meshes), so a tag centred on it is at (-21.4, 0, 35.2) mm.
TAG_IN_EE_ARM_LINK = np.array([-0.0214, 0.0, 0.0352])
# the Interbotix tag mount (`ar_tag` joint of urdf/ar_tag.urdf.xacro), a plate on that face
INTERBOTIX_TAG_MOUNT = np.array([-0.017, 0.0, 0.04155])


def station_number(given=None):
    """Return the station number: `given`, else $XSARM_STATION, else 1."""
    if given is not None:
        return int(given)
    return int(os.environ.get('XSARM_STATION', '1'))


def gripper_tag_id(station):
    return 10 * station


def block_tag_ids(station):
    return list(range(10 * station + 1, 10 * station + 10))


def default_calibration_path():
    return os.path.expanduser('~/pick_place_lab/camera_calibration.yaml')


class TagDetector:
    """Find tag36h11 tags in an image and estimate their pose in the camera frame."""

    def __init__(self, camera_matrix, distortion, sizes, default_size=None, upsample=2):
        """
        :param camera_matrix: 3x3 intrinsic matrix K
        :param distortion: distortion coefficients (OpenCV / plumb_bob order)
        :param sizes: dict tag ID -> edge of the black square [m]; other IDs are ignored
            unless `default_size` is given
        :param upsample: also search the image enlarged by this factor. On real D455
            frames that finds a tag 17-20 px across every time instead of 1 to 3 times in 10
            (the 20 mm gripper tag is about 26 px at 0.5 m), but it can miss a large tag that
            the plain image shows, so both are searched.
        Searching runs without corner refinement (~30 ms per 1280x720 frame for both scales);
        each tag found is then refined with the AprilTag method in an enlarged crop around it
        (a few ms per tag). AprilTag refinement over the whole enlarged image would take
        ~320 ms, leaving 3 frames per second. On rendered tags 20-60 px across AprilTag
        refinement puts the tag within 0.4 mm (median) of the truth, sub-pixel 2.6 mm.
        """
        self.K = np.asarray(camera_matrix, float).reshape(3, 3)
        self.D = np.asarray(distortion, float).ravel()
        self.sizes = dict(sizes)
        self.default_size = default_size
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        self.search = cv2.aruco.DetectorParameters_create()
        self.search.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
        self.refine = cv2.aruco.DetectorParameters_create()
        self.refine.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        self.upsample = upsample
        self.scales = [1] if upsample == 1 else [upsample, 1]

    def _find(self, grey, scale, parameters, min_size=0):
        """
        Tags in `grey` enlarged by `scale`: id -> 4x2 corners in the pixels of `grey`.

        `min_size` pads the enlarged image (replicating its border) to at least that many
        pixels each way: OpenCV 4.5.4's AprilTag corner refinement never returns on some
        small images (a 152x152 crop of a 20 px tag did), padded ones are fine.
        """
        scaled = grey if scale == 1 else cv2.resize(
            grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        pad = 0
        if min_size:
            pad = max(64, (min_size - min(scaled.shape[:2]) + 1) // 2)
            scaled = cv2.copyMakeBorder(scaled, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        found_corners, ids, _ = cv2.aruco.detectMarkers(
            scaled, self.dictionary, parameters=parameters)
        # back to the pixels of `grey` (centre of pixel i at i before and after resizing)
        return {int(tag_id): (c.reshape(4, 2).astype(float) - pad + 0.5) / scale - 0.5
                for c, tag_id in zip(found_corners, [] if ids is None else ids.ravel())}

    def _refined(self, grey, tag_id, rough):
        """Corners of one tag refined in an enlarged crop around it (rough ones if that fails)."""
        side = np.linalg.norm(rough[0] - rough[2]) / np.sqrt(2)
        margin = 0.6 * side + 8
        x0, y0 = np.floor(rough.min(axis=0) - margin).astype(int)
        x1, y1 = np.ceil(rough.max(axis=0) + margin).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0)
        crop = grey[y0:y1 + 1, x0:x1 + 1]
        refined = self._find(crop, self.upsample, self.refine, min_size=320).get(tag_id)
        if refined is None or np.abs(refined + [x0, y0] - rough).max() > 0.25 * side:
            return rough
        return refined + [x0, y0]

    def size_of(self, tag_id):
        return self.sizes.get(tag_id, self.default_size)

    def detect(self, image):
        """
        Detect the tags in a BGR or grey image.

        :return: dict tag ID -> (4x4 pose of the tag in the camera frame, 4x2 image corners)
        """
        grey = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners = {}  # tag id -> rough 4x2 corners; first scale found wins
        for scale in self.scales:
            for tag_id, c in self._find(grey, scale, self.search).items():
                if self.size_of(tag_id) is not None:
                    corners.setdefault(tag_id, c)
        corners = {i: self._refined(grey, i, c) for i, c in corners.items()}
        found = {}
        for tag_id, image_points in corners.items():
            size = self.size_of(tag_id)
            if size is None:
                continue
            h = size / 2
            # corner order of the detector: top-left, top-right, bottom-right, bottom-left
            model = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)
            ok, rvec, tvec = cv2.solvePnP(
                model, image_points, self.K, self.D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            T = np.eye(4)
            T[:3, :3] = cv2.Rodrigues(rvec)[0]
            T[:3, 3] = tvec.ravel()
            found[tag_id] = (T, image_points)
        return found

    def draw(self, image, found, labels=None):
        """Draw outlines, axes and labels of the detections on `image` (in place)."""
        for tag_id, (T, corners) in found.items():
            cv2.polylines(image, [corners.astype(np.int32)], True, (0, 255, 255), 2)
            rvec = cv2.Rodrigues(T[:3, :3])[0]
            cv2.drawFrameAxes(image, self.K, self.D, rvec, T[:3, 3], self.size_of(tag_id), 2)
            text = labels.get(tag_id, f'id {tag_id}') if labels else f'id {tag_id}'
            x, y = corners.max(axis=0)
            cv2.putText(image, text, (int(x) + 5, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 0), 4)
            cv2.putText(image, text, (int(x) + 5, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 1)


def mean_pose(poses):
    """Average 4x4 poses: mean position, rotation projected back onto SO(3)."""
    poses = np.asarray(poses, float)
    T = np.eye(4)
    T[:3, 3] = poses[:, :3, 3].mean(axis=0)
    U, _, Vt = np.linalg.svd(poses[:, :3, :3].sum(axis=0))
    T[:3, :3] = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    return T


def fit_rigid_transform(points_a, points_b):
    """
    Find the rigid transform T with points_b ~= T * points_a (least squares, Kabsch/SVD).

    :param points_a: Nx3 points in frame A (N >= 3, not all on one line)
    :param points_b: the same N points in frame B
    :return: (4x4 T_B_A, Nx3 residuals points_b - T * points_a)
    """
    a = np.asarray(points_a, float)
    b = np.asarray(points_b, float)
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    R = Vt.T @ np.diag([1, 1, np.linalg.det(Vt.T @ U.T)]) @ U.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = cb - R @ ca
    return T, b - (a @ R.T + T[:3, 3])


def rotation_spread(link_transforms):
    """
    How well the link's orientations pin down a point fixed on the link: the smallest singular
    value of the stacked (R_i - mean R), per point [rad, roughly]. Below about 0.25 the point's
    offset cannot be told apart from the camera's own position (the wrist barely turned).
    """
    R = np.array([T[:3, :3] for T in link_transforms])
    M = (R - R.mean(axis=0)).reshape(-1, 3)
    return float(np.linalg.svd(M, compute_uv=False)[-1] / np.sqrt(len(R)))


def fit_with_offset(points_camera, link_transforms, offset, iterations=200):
    """
    Fit the camera pose and the tag's offset on its link together (alternating least squares).

    Model: T_base_link_i @ offset = T_base_camera @ p_camera_i.

    :param points_camera: Nx3 tag centres seen by the camera
    :param link_transforms: N 4x4 poses of the tag's link in the base frame (forward kinematics)
    :param offset: starting guess of the tag centre in the link frame
    :return: (T_base_camera, residuals Nx3, offset)
    """
    cam = np.asarray(points_camera, float)
    Rs = np.array([T[:3, :3] for T in link_transforms])
    ts = np.array([T[:3, 3] for T in link_transforms])
    o = np.asarray(offset, float).copy()
    for _ in range(iterations):
        T, _ = fit_rigid_transform(cam, Rs @ o + ts)
        target = cam @ T[:3, :3].T + T[:3, 3] - ts          # = R_i o for every point
        o = np.linalg.lstsq(Rs.reshape(-1, 3), target.ravel(), rcond=None)[0]
    T, residuals = fit_rigid_transform(cam, Rs @ o + ts)
    return T, residuals, o


def fit_scale(points_a, points_b):
    """
    Scale s of the best similarity transform points_b ~= s R points_a + t (Umeyama).

    For the camera calibration (a = camera, b = base) s < 1 means the camera puts the tag
    too far away: the tag is smaller than the size given, or the edges are found slightly
    inside the black square. The effective tag size is s times the size given.
    """
    a = np.asarray(points_a, float)
    b = np.asarray(points_b, float)
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    U, S, Vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return float((S[0] + S[1] + d * S[2]) / (a ** 2).sum())


def rpy_from_matrix(R):
    """Roll, pitch, yaw [rad] with R = Rz(yaw) Ry(pitch) Rx(roll)."""
    pitch = np.arcsin(-np.clip(R[2, 0], -1.0, 1.0))
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


def format_matrix(T, indent='  '):
    return '\n'.join(indent + '[' + ', '.join(f'{v:+.4f}' for v in row) + ']' for row in T)


def save_calibration(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as f:
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=None)


def load_calibration(path):
    """Return the 4x4 pose of the camera in the base frame stored by `calibrate_camera`."""
    with open(path) as f:
        data = yaml.safe_load(f)
    return np.array(data['T_base_camera'], float)


class CameraFeed:
    """
    Latest colour image and intrinsics from the RealSense ROS driver, received in a background
    thread so that the caller's loop can run an OpenCV window.
    """

    def __init__(self, node_name='tag_camera', image_topic=IMAGE_TOPIC, info_topic=INFO_TOPIC):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image

        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node(node_name)
        self._lock = threading.Lock()
        self._image = None
        self._stamp = None
        self.info = None
        self.node.create_subscription(Image, image_topic, self._on_image, qos_profile_sensor_data)
        self.node.create_subscription(
            CameraInfo, info_topic, self._on_info, qos_profile_sensor_data)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.node)
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()

    def _spin(self):
        from rclpy.executors import ExternalShutdownException
        try:
            self._executor.spin()
        except ExternalShutdownException:  # Ctrl+C: rclpy shut the context down
            pass

    def _on_info(self, msg):
        if self.info is None:
            self.info = msg

    def _on_image(self, msg):
        channels = {'rgb8': 3, 'bgr8': 3, 'mono8': 1}.get(msg.encoding)
        if channels is None:
            return
        data = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
        image = data[:, :msg.width * channels].reshape(msg.height, msg.width, channels)
        if msg.encoding == 'rgb8':
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        elif channels == 1:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        with self._lock:
            self._image = image.copy()
            self._stamp = time.monotonic()

    def wait_ready(self, timeout=10.0):
        """Wait for the intrinsics and a first image; return False on timeout."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.info is not None and self._image is not None:
                return True
            time.sleep(0.05)
        return False

    def latest(self):
        """Return (BGR image, monotonic arrival time) of the newest frame, or (None, None)."""
        with self._lock:
            return self._image, self._stamp

    def detector(self, sizes, default_size=None):
        return TagDetector(self.info.k, self.info.d, sizes, default_size)

    def shutdown(self):
        self._executor.shutdown(timeout_sec=1.0)
        self._thread.join(timeout=2.0)
        self.node.destroy_node()
