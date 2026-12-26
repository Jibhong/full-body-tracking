
from __future__ import annotations

import argparse
import queue
import threading
import time

from pathlib import Path
from collections import deque

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import torch

from OpenGL.GL import *
from OpenGL.GLU import *
from pyopengltk import OpenGLFrame

from PIL import Image, ImageTk

from dataset import (
    make_ray_features,
    PELVIS_LEFT_HIP,
    PELVIS_RIGHT_HIP,
)

from triangulate import (
    pelvis_center,
    triangulate_pose,
    triangulate_sequence,
)

from model import MultiViewPoseNet

from image_to_point import (
    create_model,
    process_image,
)


EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (15, 17),
    (15, 18), (15, 19),
    (12, 14), (14, 16), (16, 20),
    (16, 21), (16, 22),
]

IMAGE_HEIGHT = 480
NUM_VIEWS = 3
NUM_JOINTS = 23
FPS_HISTORY = 100


# =============================================================
# Camera capture
# =============================================================

class LatestFrame:
    """Capture frames in a background thread, keeping the newest frame."""

    def __init__(self, index: int):

        self.index = index
        self.cap = cv2.VideoCapture(index)

        if not self.cap.isOpened():
            raise IOError(f"Could not open camera {index}")

        self.cap.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG"),
        )

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        print(
            f"Camera {index}: "
            f"{int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
            f"{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
            f"@ {self.cap.get(cv2.CAP_PROP_FPS):.0f} FPS"
        )

        self.frame = None
        self.lock = threading.Lock()
        self.running = True

        self.thread = threading.Thread(
            target=self._loop,
            daemon=True,
        )

        self.thread.start()

    def _loop(self):

        while self.running:

            ok, frame = self.cap.read()

            with self.lock:
                self.frame = frame if ok else None

            if not ok:
                time.sleep(0.01)

    def get_frame(self):

        with self.lock:

            if self.frame is None:
                return None

            return self.frame.copy()

    def release(self):

        self.running = False

        self.thread.join(timeout=1.0)

        self.cap.release()


def detect_cameras(max_index=10):

    found = []

    for index in range(max_index):

        cap = cv2.VideoCapture(index)

        if cap.isOpened():

            ok, _ = cap.read()

            if ok:
                found.append(index)

        cap.release()

    return found


def crop_camera_frame(
    frame,
    width,
    height,
    grayscale=False,
):
    """
    Center-crop to the requested aspect ratio, then resize.

    Returns:
        resized image
        crop x offset
        crop y offset
        horizontal resize scale
        vertical resize scale
    """

    h, w = frame.shape[:2]

    target_ratio = width / height

    x0 = 0
    y0 = 0
    crop_w = w
    crop_h = h

    if w / h > target_ratio:

        crop_w = max(
            1,
            int(round(h * target_ratio)),
        )

        x0 = (w - crop_w) // 2

        frame = frame[
            :,
            x0:x0 + crop_w,
        ]

    else:

        crop_h = max(
            1,
            int(round(w / target_ratio)),
        )

        y0 = (h - crop_h) // 2

        frame = frame[
            y0:y0 + crop_h,
            :,
        ]

    scale_x = width / crop_w
    scale_y = height / crop_h

    frame = cv2.resize(
        frame,
        (width, height),
        interpolation=cv2.INTER_AREA,
    )

    if grayscale:

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY,
        )

        frame = cv2.cvtColor(
            gray,
            cv2.COLOR_GRAY2BGR,
        )

    return frame, x0, y0, scale_x, scale_y


def adjust_intrinsics(
    k,
    x0,
    y0,
    scale_x,
    scale_y,
):
    """Adjust camera intrinsics after cropping and resizing."""

    result = k.copy()

    result[0, 0] *= scale_x
    result[0, 1] *= scale_x
    result[0, 2] = (result[0, 2] - x0) * scale_x

    result[1, 0] *= scale_y
    result[1, 1] *= scale_y
    result[1, 2] = (result[1, 2] - y0) * scale_y

    return result


BASE_WIDTH = 640
BASE_HEIGHT = 480


def undistort_to_base(frame, k, dist):
    """Centre-crop + resize to 640x480, then undistort with K/dist.

    Calibration (calibrate.py) works in exactly these 640x480
    centre-crop coordinates, so this makes live frames match the
    calibration regardless of the sensor resolution the driver
    actually returns. Returns (image, K) in undistorted 640x480
    coordinates; K is unchanged when dist is None or all zero.
    """
    h, w = frame.shape[:2]
    cw, ch = min(w, round(h * BASE_WIDTH / BASE_HEIGHT)), \
        min(h, round(w * BASE_HEIGHT / BASE_WIDTH))
    x, y = (w - cw) // 2, (h - ch) // 2
    img = cv2.resize(frame[y:y + ch, x:x + cw], (BASE_WIDTH, BASE_HEIGHT),
                     interpolation=cv2.INTER_AREA)
    if dist is None or not np.any(dist):
        return img, k.copy()
    k_new, _ = cv2.getOptimalNewCameraMatrix(
        k, dist, (BASE_WIDTH, BASE_HEIGHT), alpha=0)
    return cv2.undistort(img, k, dist, None, k_new), k_new


def make_live_ray_features(
    keypoints,
    scores,
    valid,
    camera_k,
    camera_c2w,
):
    """
    Same ray convention as dataset.make_ray_features,
    but supports separate intrinsics for each live camera.
    """

    views, frames, joints, _ = keypoints.shape

    centers = camera_c2w[:, :3, 3]
    rig_center = centers.mean(axis=0)

    result = np.zeros(
        (frames, views, joints, 7),
        dtype=np.float32,
    )

    for view in range(views):

        inv_k = np.linalg.inv(camera_k[view])

        uv1 = np.concatenate(
            [
                keypoints[view],
                np.ones(
                    (frames, joints, 1),
                    dtype=np.float32,
                ),
            ],
            axis=-1,
        )

        camera_rays = uv1 @ inv_k.T

        camera_rays[..., 1] *= -1.0
        camera_rays[..., 2] *= -1.0

        world_rays = (
            camera_rays
            @ camera_c2w[view, :3, :3].T
        )

        lengths = np.linalg.norm(
            world_rays,
            axis=-1,
            keepdims=True,
        )

        world_rays /= np.maximum(
            lengths,
            1e-8,
        )

        origin = (
            centers[view] - rig_center
        ) / 3.0

        result[:, view, :, :3] = origin
        result[:, view, :, 3:6] = world_rays

        conf = np.clip(
            scores[view],
            0.0,
            1.0,
        )

        conf *= valid[view, :, None].astype(
            np.float32
        )

        result[:, view, :, 6] = conf

    return result

def make_facing_c2w(joints, frame, c2w):
    """All views share one camera, level with the pelvis, facing the actor."""

    # World up: ankles -> nose, snapped to the nearest axis
    body = (joints[:, 0] - joints[:, [15, 16]].mean(axis=1)).mean(axis=0)
    axis = int(np.argmax(np.abs(body)))
    up = np.zeros(3, dtype=np.float32)
    up[axis] = np.sign(body[axis])

    left = joints[frame, PELVIS_LEFT_HIP]
    right = joints[frame, PELVIS_RIGHT_HIP]
    target = (left + right) * 0.5

    # Direction the actor is facing
    forward = np.cross(up, right - left)
    forward /= max(np.linalg.norm(forward), 1e-8)

    # Keep the average calibration distance
    distance = np.linalg.norm(c2w[:, :3, 3] - target, axis=1).mean()

    # Camera looks along -Z, so +Z points from actor to camera
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 0] = np.cross(up, forward)
    pose[:3, 1] = up
    pose[:3, 2] = forward
    pose[:3, 3] = target + forward * distance

    return np.repeat(pose[None], NUM_VIEWS, axis=0)

# =============================================================
# Main viewer
# =============================================================


class PoseGLWidget(OpenGLFrame):

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)

        self.prediction = None
        self.ground_truth = None
        self.show_ground_truth = True

        self.rotation_x = 15.0
        self.rotation_y = -20.0
        self.zoom = 3.0

        self.pan_x = 0.0
        self.pan_y = 0.0

        self.last_mouse = None
        self.initialized = False

        self.bind("<ButtonPress-1>", self._mouse_down)
        self.bind("<B1-Motion>", self._mouse_drag)
        self.bind("<ButtonRelease-1>", self._mouse_up)

        self.bind("<MouseWheel>", self._mouse_wheel)
        self.bind("<Button-4>", lambda e: self._zoom(1.1))
        self.bind("<Button-5>", lambda e: self._zoom(0.9))

        self.bind("<Configure>", self._on_resize)

    # ---------------------------------------------------------
    # OpenGL initialization
    # ---------------------------------------------------------

    def initgl(self):

        self.tkMakeCurrent()

        glClearColor(0.055, 0.065, 0.085, 1.0)

        glEnable(GL_DEPTH_TEST)
        glEnable(GL_POINT_SMOOTH)
        glEnable(GL_LINE_SMOOTH)

        glHint(GL_LINE_SMOOTH_HINT, GL_NICEST)
        glHint(GL_POINT_SMOOTH_HINT, GL_NICEST)

        glEnable(GL_BLEND)

        glBlendFunc(
            GL_SRC_ALPHA,
            GL_ONE_MINUS_SRC_ALPHA,
        )

        glPointSize(9.0)
        glLineWidth(3.0)

        self.initialized = True

        self._resize_viewport()

        self.redraw()

    # ---------------------------------------------------------
    # Viewport
    # ---------------------------------------------------------

    def _resize_viewport(self):

        if not self.initialized:
            return

        width = max(1, self.winfo_width())
        height = max(1, self.winfo_height())

        glViewport(0, 0, width, height)

        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()

        gluPerspective(
            45.0,
            width / height,
            0.01,
            100.0,
        )

        glMatrixMode(GL_MODELVIEW)

    def _on_resize(self, event):

        if not self.initialized:
            return

        try:
            self.tkMakeCurrent()
            self._resize_viewport()
            self.redraw()

        except Exception as exc:
            print("OpenGL resize error:", exc)

    # ---------------------------------------------------------
    # Pose
    # ---------------------------------------------------------

    def set_pose(
        self,
        prediction,
        ground_truth=None,
        show_ground_truth=True,
    ):

        self.prediction = (
            None if prediction is None
            else np.asarray(
                prediction,
                dtype=np.float32,
            ).copy()
        )

        self.ground_truth = (
            None if ground_truth is None
            else np.asarray(
                ground_truth,
                dtype=np.float32,
            ).copy()
        )

        self.show_ground_truth = show_ground_truth

        self.redraw()

    # ---------------------------------------------------------
    # Mouse controls
    # ---------------------------------------------------------

    def _mouse_down(self, event):

        self.last_mouse = (event.x, event.y)

    def _mouse_up(self, event):

        self.last_mouse = None

    def _mouse_drag(self, event):

        if self.last_mouse is None:
            return

        dx = event.x - self.last_mouse[0]
        dy = event.y - self.last_mouse[1]

        self.rotation_y += dx * 0.6
        self.rotation_x += dy * 0.6

        self.last_mouse = (event.x, event.y)

        self.redraw()

    def _mouse_wheel(self, event):

        factor = 1.1 if event.delta > 0 else 0.9

        self._zoom(factor)

    def _zoom(self, factor):

        self.zoom = float(
            np.clip(
                self.zoom * factor,
                0.5,
                20.0,
            )
        )

        self.redraw()

    # ---------------------------------------------------------
    # Skeleton rendering
    # ---------------------------------------------------------

    def _draw_skeleton(self, points, color):

        if points is None:
            return

        points = np.asarray(
            points,
            dtype=np.float32,
        )

        if points.shape != (NUM_JOINTS, 3):
            return

        # Triangulation leaves joints seen in <2 views as NaN; draw
        # the rest of the skeleton instead of nothing.
        finite = np.isfinite(points).all(axis=1)

        glColor3f(*color)

        # Bones
        glBegin(GL_LINES)

        for a, b in EDGES:
            if finite[a] and finite[b]:
                glVertex3fv(points[a])
                glVertex3fv(points[b])

        glEnd()

        # Joints
        glPointSize(9.0)

        glBegin(GL_POINTS)

        for point, is_finite in zip(points, finite):
            if is_finite:
                glVertex3fv(point)

        glEnd()

    # ---------------------------------------------------------
    # Rendering
    # ---------------------------------------------------------

    def redraw(self):

        if not self.initialized:
            return

        if not self.winfo_exists():
            return

        try:

            # IMPORTANT: Activate the OpenGL context.
            self.tkMakeCurrent()

            glClear(
                GL_COLOR_BUFFER_BIT
                | GL_DEPTH_BUFFER_BIT
            )

            glMatrixMode(GL_MODELVIEW)
            glLoadIdentity()

            gluLookAt(
                0.0,
                0.0,
                self.zoom,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
            )

            glTranslatef(
                self.pan_x,
                self.pan_y,
                0.0,
            )

            glRotatef(
                self.rotation_x,
                1.0,
                0.0,
                0.0,
            )

            glRotatef(
                self.rotation_y,
                0.0,
                1.0,
                0.0,
            )

            # Ground truth
            if self.show_ground_truth:

                self._draw_skeleton(
                    self.ground_truth,
                    (1.0, 0.55, 0.15),
                )

            # Prediction
            self._draw_skeleton(
                self.prediction,
                (0.1, 0.85, 1.0),
            )

            # IMPORTANT: Present the rendered frame.
            self.tkSwapBuffers()

        except Exception as exc:

            print("OpenGL rendering error:", exc)

class PoseViewer:

    def __init__(
        self,
        root,
        data_dir,
        checkpoint_path,
        device_name,
        pose_device="cuda",
        det_interval=100,
        threshold=0.3,
        batch_size=256,
        max_frames=0,
        image_cache_size=60,
        calib_path=None,
        triangulate=False,
    ):

        self.triangulate = triangulate

        self.root = root
        self.root.title("Multi-view 3D Pose Viewer")
        self.root.geometry("1550x1000")

        self.device = torch.device(device_name)
        self.pose_device = pose_device

        self.det_interval = det_interval
        self.threshold = threshold
        self.batch_size = batch_size
        self.max_frames = max_frames

        self.image_cache_size = image_cache_size

        if self.device.type == "cuda":

            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

            torch.set_float32_matmul_precision("high")

        self.data_root = Path(data_dir).resolve()
        self.checkpoint_path = checkpoint_path

        self.pose_model = None
        self.model = None

        self.sequence_path = None

        self.prediction = None
        self.target = None

        self.keypoints = None
        self.scores = None
        self.valid = None

        self.camera_k = None
        self.camera_c2w = None

        # Live calibration, decoupled from any loaded sequence:
        # loaded via --calib (or a calibration-only folder) and used
        # by live mode. Falls back to the loaded sequence's cameras
        # only when no explicit calibration was loaded.
        self.calib_path = None
        self.live_k = None
        self.live_dist = None

        self.frame_count = 0
        self.frame_index = 0

        self.playing = False
        self.loading = False
        self.after_id = None

        self.next_frame_time = 0.0

        self.fps = tk.DoubleVar(value=30.0)
        self.show_ground_truth = tk.BooleanVar(value=True)

        # 3D plot visibility
        self.show_3d_plot = tk.BooleanVar(value=True)
        self.plot_initialized = False

        # live camera visibility
        self.show_camera_images = tk.BooleanVar(value=True)

        # GUI FPS
        self.gui_frame_times = deque(maxlen=FPS_HISTORY)

        self.updating_slider = False

        self.image_cache = {}
        self.image_refs = [None] * NUM_VIEWS

        self.worker_queue = queue.Queue()

        self.pred_scatter = None
        self.gt_scatter = None

        self.pred_lines = []
        self.gt_lines = []

        # -----------------------------------------------------
        # Live camera state
        # -----------------------------------------------------

        self.live_mode = False
        self.live_after_id = None
        self.live_tick = 0

        self.live_cameras = {}
        self.live_indices = [0] * NUM_VIEWS

        self.live_states = [
            {} for _ in range(NUM_VIEWS)
        ]

        self.live_results = [None] * NUM_VIEWS
        self.live_infer_ms = [0.0] * NUM_VIEWS

        self.live_prediction = None
        self.saved_prediction = None

        self.live_width = tk.IntVar(value=640)
        self.live_height = tk.IntVar(value=480)
        self.live_grayscale = tk.BooleanVar(value=False)
        self.live_skip = tk.IntVar(value=1)

        self.live_facing = tk.BooleanVar(value=False)
        self.facing_c2w = None
        self.joints3d = None

        self.live_camera_vars = [
            tk.StringVar(value="0")
            for _ in range(NUM_VIEWS)
        ]

        self.live_crop_width = 640
        self.live_crop_height = 480
        self.live_skip_value = 1

        self.available_cameras = []

        self._build_ui()

        if calib_path:
            self.load_calibration(Path(calib_path))

        self._load_model()
        self._load_pose_model()
        self._populate_sequences()

        self.root.after(
            100,
            self._poll_worker,
        )

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close,
        )

    # =========================================================
    # GUI
    # =========================================================

    def _build_ui(self):

        top = ttk.Frame(
            self.root,
            padding=8,
        )

        top.pack(fill=tk.X)

        ttk.Label(
            top,
            text="Data folder:",
        ).pack(side=tk.LEFT)

        self.folder_label = ttk.Label(
            top,
            text=str(self.data_root),
            width=48,
        )

        self.folder_label.pack(
            side=tk.LEFT,
            padx=5,
        )

        self.folder_button = ttk.Button(
            top,
            text="Choose data folder",
            command=self.choose_data_folder,
        )

        self.folder_button.pack(
            side=tk.LEFT,
            padx=4,
        )

        ttk.Label(
            top,
            text="Sequence:",
        ).pack(
            side=tk.LEFT,
            padx=(12, 4),
        )

        self.sequence_var = tk.StringVar()

        self.sequence_box = ttk.Combobox(
            top,
            textvariable=self.sequence_var,
            state="readonly",
            width=22,
        )

        self.sequence_box.pack(side=tk.LEFT)

        self.sequence_box.bind(
            "<<ComboboxSelected>>",
            self.on_sequence_selected,
        )

        self.checkpoint_button = ttk.Button(
            top,
            text="Choose checkpoint",
            command=self.choose_checkpoint,
        )

        self.checkpoint_button.pack(
            side=tk.LEFT,
            padx=(12, 4),
        )

        self.checkpoint_label = ttk.Label(
            top,
            text=Path(self.checkpoint_path).name,
            width=22,
        )

        self.checkpoint_label.pack(side=tk.LEFT)

        self.status = ttk.Label(
            self.root,
            text="Initializing...",
            padding=(10, 4),
        )

        self.status.pack(fill=tk.X)

        # -----------------------------------------------------
        # Live camera controls
        # -----------------------------------------------------

        live_frame = ttk.LabelFrame(
            self.root,
            text="Live Cameras",
            padding=6,
        )

        live_frame.pack(
            fill=tk.X,
            padx=8,
            pady=4,
        )

        self.available_cameras = detect_cameras()

        camera_row = ttk.Frame(live_frame)
        camera_row.pack(fill=tk.X)

        camera_values = (
            [str(index) for index in self.available_cameras]
            if self.available_cameras
            else ["0"]
        )

        for view in range(NUM_VIEWS):

            ttk.Label(
                camera_row,
                text=f"View {view}:",
            ).pack(
                side=tk.LEFT,
                padx=(6, 2),
            )

            self.live_camera_vars[view].set(
                camera_values[0]
            )

            ttk.Combobox(
                camera_row,
                textvariable=self.live_camera_vars[view],
                values=camera_values,
                state="readonly",
                width=5,
            ).pack(
                side=tk.LEFT,
                padx=3,
            )

        ttk.Label(
            camera_row,
            text="Crop W:",
        ).pack(
            side=tk.LEFT,
            padx=(12, 2),
        )

        ttk.Spinbox(
            camera_row,
            from_=64,
            to=3840,
            increment=16,
            textvariable=self.live_width,
            width=6,
        ).pack(side=tk.LEFT)

        ttk.Label(
            camera_row,
            text="H:",
        ).pack(
            side=tk.LEFT,
            padx=(4, 2),
        )

        ttk.Spinbox(
            camera_row,
            from_=64,
            to=2160,
            increment=16,
            textvariable=self.live_height,
            width=6,
        ).pack(side=tk.LEFT)

        ttk.Checkbutton(
            camera_row,
            text="Grayscale",
            variable=self.live_grayscale,
        ).pack(
            side=tk.LEFT,
            padx=8,
        )

        ttk.Label(
            camera_row,
            text="Inference skip:",
        ).pack(
            side=tk.LEFT,
            padx=(8, 2),
        )

        ttk.Spinbox(
            camera_row,
            from_=1,
            to=60,
            textvariable=self.live_skip,
            width=4,
        ).pack(side=tk.LEFT)

        self.live_start_button = ttk.Button(
            camera_row,
            text="Start cameras",
            command=self.start_live_cameras,
        )

        self.live_start_button.pack(
            side=tk.LEFT,
            padx=(12, 4),
        )

        self.live_stop_button = ttk.Button(
            camera_row,
            text="Stop cameras",
            command=self.stop_live_cameras,
            state=tk.DISABLED,
        )

        self.live_stop_button.pack(side=tk.LEFT)

        ttk.Checkbutton(
            live_frame,
            text="Test: all 3 views face actor",
            variable=self.live_facing,
        ).pack(anchor=tk.W, padx=6)

        self.live_info_label = ttk.Label(
            live_frame,
            text="Select cameras and start live mode.",
        )

        self.live_info_label.pack(
            anchor=tk.W,
            padx=6,
            pady=(4, 0),
        )

        # -----------------------------------------------------
        # Camera images
        # -----------------------------------------------------

        self.image_frame = ttk.LabelFrame(
            self.root,
            text="2D Pose Detection",
            padding=6,
        )

        self.image_frame.pack(
            fill=tk.X,
            padx=8,
            pady=4,
        )

        self.image_labels = []

        for view in range(NUM_VIEWS):

            col = ttk.Frame(self.image_frame)

            col.pack(
                side=tk.LEFT,
                expand=True,
                fill=tk.BOTH,
                padx=4,
            )

            ttk.Label(
                col,
                text=f"Camera {view}",
            ).pack()

            label = ttk.Label(
                col,
                text="No image",
                anchor=tk.CENTER,
            )

            label.pack(
                fill=tk.BOTH,
                expand=True,
            )

            self.image_labels.append(label)

        # -----------------------------------------------------
        # OpenGL 3D plot
        # -----------------------------------------------------

        self.plot_frame = ttk.LabelFrame(
            self.root,
            text="3D Skeleton — Pelvis Relative (metres)",
            padding=4,
        )

        self.plot_frame.pack(
            fill=tk.BOTH,
            expand=True,
            padx=8,
            pady=4,
        )

        self.gl_view = PoseGLWidget(
            self.plot_frame,
            width=900,
            height=600,
        )

        self.gl_view.pack(
            fill=tk.BOTH,
            expand=True,
        )

        self.plot_initialized = True

        # -----------------------------------------------------
        # Playback controls
        # -----------------------------------------------------

        self.controls = ttk.Frame(
            self.root,
            padding=8,
        )

        self.controls.pack(
            side=tk.BOTTOM,
            fill=tk.X,
            before=self.plot_frame,
        )
        controls = self.controls

        self.play_button = ttk.Button(
            controls,
            text="Play",
            command=self.toggle_play,
            state=tk.DISABLED,
        )

        self.play_button.pack(side=tk.LEFT)

        ttk.Button(
            controls,
            text="Previous",
            command=lambda: self.set_frame(self.frame_index - 1),
        ).pack(
            side=tk.LEFT,
            padx=3,
        )

        ttk.Button(
            controls,
            text="Next",
            command=lambda: self.set_frame(self.frame_index + 1),
        ).pack(
            side=tk.LEFT,
            padx=3,
        )

        self.frame_scale = ttk.Scale(
            controls,
            from_=0,
            to=0,
            orient=tk.HORIZONTAL,
            command=self.on_slider,
            state=tk.DISABLED,
        )

        self.frame_scale.pack(
            side=tk.LEFT,
            fill=tk.X,
            expand=True,
            padx=10,
        )

        self.frame_label = ttk.Label(
            controls,
            text="Frame 0 / 0",
            width=16,
        )

        self.frame_label.pack(side=tk.LEFT)

        ttk.Label(
            controls,
            text="Playback FPS:",
        ).pack(
            side=tk.LEFT,
            padx=(12, 3),
        )

        ttk.Spinbox(
            controls,
            from_=1,
            to=120,
            increment=1,
            textvariable=self.fps,
            width=5,
        ).pack(side=tk.LEFT)

        ttk.Checkbutton(
            controls,
            text="Show ground truth",
            variable=self.show_ground_truth,
            command=self.update_frame,
        ).pack(
            side=tk.LEFT,
            padx=8,
        )
        
        ttk.Checkbutton(
            controls,
            text="Show 3D plot",
            variable=self.show_3d_plot,
            command=self.toggle_3d_plot,
        ).pack(
            side=tk.LEFT,
            padx=8,
        )

        ttk.Checkbutton(
            controls,
            text="Show camera images",
            variable=self.show_camera_images,
            command=self.toggle_camera_images,
        ).pack(
            side=tk.LEFT,
            padx=8,
        )

        self.gui_fps_label = ttk.Label(
            controls,
            text="GUI FPS: 0.0",
            width=14,
        )

        self.gui_fps_label.pack(
            side=tk.RIGHT,
            padx=8,
        )

    # =========================================================
    # GUI FPS
    # =========================================================

    def _reset_gui_fps(self):

        self.gui_frame_times.clear()

        self.gui_fps_label.config(
            text="GUI FPS: 0.0"
        )

    def _update_gui_fps(self):

        now = time.perf_counter()

        self.gui_frame_times.append(now)

        if len(self.gui_frame_times) < 2:
            return

        elapsed = (
            self.gui_frame_times[-1]
            - self.gui_frame_times[0]
        )

        if elapsed <= 0:
            return

        gui_fps = (
            len(self.gui_frame_times) - 1
        ) / elapsed

        self.gui_fps_label.config(
            text=f"GUI FPS: {gui_fps:.1f}"
        )

    # =========================================================
    # Live calibration (independent of sequences)
    # =========================================================

    def load_calibration(self, path: Path):
        """Load cameras.npz (K_views / K, dist_views, cam_to_world).

        Sets the intrinsics/extrinsics live mode uses. Works without
        any sequence: a calibration folder has no view images, so
        loading it as a sequence would produce empty predictions.
        """
        cam = np.load(path / "cameras.npz")
        if "cam_to_world" not in cam.files:
            raise ValueError(f"{path}: cameras.npz has no cam_to_world")
        self.calib_path = path
        self.live_k = (
            cam["K_views"].astype(np.float32)
            if "K_views" in cam.files
            else np.stack([cam["K"].astype(np.float32)] * NUM_VIEWS)
        )
        self.live_dist = (
            cam["dist_views"].astype(np.float32)
            if "dist_views" in cam.files
            else None
        )
        self.camera_k = self.live_k[0]
        self.camera_c2w = cam["cam_to_world"].astype(np.float32)
        self.status.config(text=f"Calibration loaded: {path.name}")

    # =========================================================
    # Models
    # =========================================================

    def _load_model(self):

        if self.triangulate:
            # 3D comes from classical triangulation of the 2D
            # detections; no trained checkpoint is needed.
            self.model = None
            self.status.config(
                text="Triangulation mode: 2D detections only, "
                     "no 3D checkpoint."
            )
            return

        path = Path(self.checkpoint_path)

        if not path.exists():

            self.status.config(
                text=f"Checkpoint not found: {path}"
            )

            return

        try:

            checkpoint = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
            )

            self.model = MultiViewPoseNet()

            self.model.load_state_dict(
                checkpoint["model"]
            )

            self.model.to(self.device)
            self.model.eval()

            self.status.config(
                text=f"3D model loaded: {path.name}"
            )

        except Exception as exc:

            messagebox.showerror(
                "Checkpoint error",
                str(exc),
            )

            self.model = None

    def _load_pose_model(self):

        try:

            self.status.config(
                text=f"Loading RTMPose on {self.pose_device}..."
            )

            self.root.update_idletasks()

            self.pose_model = create_model(
                mode="lightweight",
                backend="onnxruntime",
                device=self.pose_device,
            )

            self.status.config(
                text="RTMPose and YOLOX loaded."
            )

        except Exception as exc:

            messagebox.showerror(
                "Pose model error",
                str(exc),
            )

            self.pose_model = None

    def choose_checkpoint(self):

        if self.live_mode:
            self.stop_live_cameras()

        path = filedialog.askopenfilename(
            title="Select trained model checkpoint",
            filetypes=[
                ("PyTorch checkpoint", "*.pth"),
                ("All files", "*.*"),
            ],
        )

        if not path:
            return

        self.checkpoint_path = path

        self.checkpoint_label.config(
            text=Path(path).name
        )

        self._load_model()

        if self.sequence_path is not None:
            self.load_sequence(self.sequence_path)

    # =========================================================
    # Sequence selection
    # =========================================================

    def choose_data_folder(self):

        if self.live_mode:
            self.stop_live_cameras()

        path = filedialog.askdirectory(
            title="Select data folder or sequence folder"
        )

        if not path:
            return

        selected = Path(path)

        if (selected / "cameras.npz").exists():

            self.data_root = selected.parent

            self.folder_label.config(
                text=str(self.data_root)
            )

            self._set_sequence_names(
                [selected.name]
            )

            self.sequence_var.set(
                selected.name
            )

            self.load_sequence(selected)

        else:

            self.data_root = selected

            self.folder_label.config(
                text=str(selected)
            )

            self._populate_sequences()

    def _set_sequence_names(self, names):

        self.sequence_box["values"] = names

        if names:
            self.sequence_box.current(0)

    def _populate_sequences(self):

        if not self.data_root.exists():

            messagebox.showerror(
                "Folder not found",
                str(self.data_root),
            )

            return

        sequences = sorted(
            p for p in self.data_root.iterdir()
            if p.is_dir()
            and (p / "cameras.npz").exists()
            and (p / "joints3d.npy").exists()
        )

        self._set_sequence_names(
            [p.name for p in sequences]
        )

        if sequences:

            self.load_sequence(sequences[0])

        else:

            self.sequence_path = None

            self.status.config(
                text="No sequences containing cameras.npz and joints3d.npy found."
            )

    def on_sequence_selected(self, _event=None):

        if self.live_mode:
            self.stop_live_cameras()

        name = self.sequence_var.get()

        if name:

            self.load_sequence(
                self.data_root / name
            )

    # =========================================================
    # Background sequence processing
    # =========================================================

    def load_sequence(self, path: Path):

        if self.live_mode:
            self.stop_live_cameras()

        if self.loading:
            return

        if self.pose_model is None or (
            not self.triangulate and self.model is None
        ):

            messagebox.showwarning(
                "Models required",
                "The 2D pose model is required"
                + ("" if self.triangulate
                    else " and a 3D checkpoint is required."),
            )

            return

        self.stop_playback()

        self.loading = True

        self.sequence_path = path

        self.play_button.configure(
            state=tk.DISABLED
        )

        self.frame_scale.configure(
            state=tk.DISABLED
        )

        self.folder_button.configure(
            state=tk.DISABLED
        )

        self.checkpoint_button.configure(
            state=tk.DISABLED
        )

        self.status.config(
            text=f"Processing images: {path.name}"
        )

        self.image_cache.clear()
        self._reset_gui_fps()

        self.plot_initialized = False

        thread = threading.Thread(
            target=self._sequence_worker,
            args=(path,),
            daemon=True,
        )

        thread.start()

    def _sequence_worker(self, path):

        try:

            cameras = np.load(
                path / "cameras.npz"
            )

            # Per-view intrinsics (rig calibrations store K_views;
            # rendered sequences share one K for all views).
            if "K_views" in cameras.files:
                Ks = cameras["K_views"].astype(np.float32)
            else:
                Ks = np.stack(
                    [cameras["K"].astype(np.float32)] * NUM_VIEWS
                )
            k = Ks[0]

            c2w = cameras["cam_to_world"].astype(
                np.float32
            )

            joints = np.load(
                path / "joints3d.npy"
            ).astype(np.float32)

            if joints.ndim != 3 or joints.shape[1:] != (23, 3):

                raise ValueError(
                    f"Unexpected joints3d shape: {joints.shape}"
                )

            if c2w.shape != (NUM_VIEWS, 4, 4):

                raise ValueError(
                    f"Expected 3 camera transforms, got {c2w.shape}"
                )

            if Ks.shape != (NUM_VIEWS, 3, 3):
                raise ValueError(f"Unexpected K shape: {Ks.shape}")

            frame_count = len(joints)

            if self.max_frames > 0:

                frame_count = min(
                    frame_count,
                    self.max_frames,
                )

            if frame_count == 0:
                raise ValueError("Sequence contains no frames.")

            if not any(
                (path / f"view{v}" / f"000000.png").exists()
                for v in range(NUM_VIEWS)
            ):
                raise ValueError(
                    f"{path} has no view images (calibration-only "
                    "folder? use --calib instead of loading it as "
                    "a sequence)."
                )

            keypoints = np.zeros(
                (NUM_VIEWS, frame_count, NUM_JOINTS, 2),
                dtype=np.float32,
            )

            scores = np.zeros(
                (NUM_VIEWS, frame_count, NUM_JOINTS),
                dtype=np.float32,
            )

            valid = np.zeros(
                (NUM_VIEWS, frame_count),
                dtype=bool,
            )

            states = [
                {} for _ in range(NUM_VIEWS)
            ]

            # -------------------------------------------------
            # Extract 2D landmarks
            # -------------------------------------------------

            for frame in range(frame_count):

                for view in range(NUM_VIEWS):

                    image_path = (
                        path
                        / f"view{view}"
                        / f"{frame:06d}.png"
                    )

                    img = cv2.imread(
                        str(image_path),
                        cv2.IMREAD_COLOR,
                    )

                    if img is None:
                        continue

                    kpts, conf = process_image(
                        self.pose_model,
                        img,
                        threshold=self.threshold,
                        state=states[view],
                        det_interval=self.det_interval,
                    )

                    if kpts is None or conf is None:
                        continue

                    kpts = np.asarray(
                        kpts,
                        dtype=np.float32,
                    )

                    conf = np.asarray(
                        conf,
                        dtype=np.float32,
                    )

                    if kpts.shape != (NUM_JOINTS, 2):
                        continue

                    if conf.shape != (NUM_JOINTS,):
                        continue

                    keypoints[view, frame] = np.nan_to_num(
                        kpts,
                        nan=0.0,
                    )

                    scores[view, frame] = np.clip(
                        np.nan_to_num(conf),
                        0.0,
                        1.0,
                    )

                    valid[view, frame] = True

                if frame % 10 == 0 or frame == frame_count - 1:

                    self.worker_queue.put(
                        (
                            "progress",
                            f"2D extraction: {frame + 1}/{frame_count} frames"
                        )
                    )

            # -------------------------------------------------
            # Camera ray features (model input only)
            # -------------------------------------------------

            features = (
                make_ray_features(
                    keypoints,
                    scores,
                    valid,
                    k,
                    c2w,
                )
                if not self.triangulate
                else None
            )

            # -------------------------------------------------
            # Pelvis-relative ground truth
            # -------------------------------------------------

            pelvis = (
                joints[:frame_count, PELVIS_LEFT_HIP]
                + joints[:frame_count, PELVIS_RIGHT_HIP]
            ) * 0.5

            target = (
                joints[:frame_count]
                - pelvis[:, None, :]
            )

            # -------------------------------------------------
            # 3D: classical triangulation, or batched model inference
            # -------------------------------------------------

            tri_ok = None

            if self.triangulate:
                prediction, tri_ok = triangulate_sequence(
                    keypoints[:, :frame_count],
                    scores[:, :frame_count],
                    valid[:, :frame_count],
                    Ks,
                    c2w,
                    threshold=self.threshold,
                )
                self.worker_queue.put(
                    (
                        "progress",
                        f"Triangulated {frame_count} frames "
                        f"({tri_ok.mean() * 100:.1f}% of joints)",
                    )
                )
            else:
                outputs = []

                with torch.inference_mode():

                    for start in range(
                        0,
                        frame_count,
                        self.batch_size,
                    ):

                        end = min(
                            start + self.batch_size,
                            frame_count,
                        )

                        batch = torch.from_numpy(
                            np.ascontiguousarray(
                                features[start:end]
                            )
                        ).to(
                            self.device,
                            non_blocking=True,
                        )

                        prediction = self.model(batch)

                        outputs.append(
                            prediction.cpu().numpy()
                        )

                        del batch
                        del prediction

                        self.worker_queue.put(
                            (
                                "progress",
                                f"3D inference: {end}/{frame_count} frames"
                            )
                        )

                prediction = np.concatenate(
                    outputs,
                    axis=0,
                )

            self.worker_queue.put(
                (
                    "done",
                    {
                        "joints": joints[:frame_count],
                        "prediction": prediction,
                        "target": target,
                        "keypoints": keypoints,
                        "scores": scores,
                        "valid": valid,
                        "K": k,
                        "Ks": Ks,
                        "tri_ok": tri_ok,
                        "c2w": c2w,
                        "frame_count": frame_count,
                    },
                )
            )

        except Exception as exc:

            self.worker_queue.put(
                (
                    "error",
                    str(exc),
                )
            )

    # =========================================================
    # Worker communication
    # =========================================================

    def _poll_worker(self):

        try:

            while True:

                message, data = self.worker_queue.get_nowait()

                if message == "progress":

                    self.status.config(
                        text=data
                    )

                elif message == "error":

                    self.loading = False

                    self._set_controls_enabled(False)

                    messagebox.showerror(
                        "Sequence processing error",
                        data,
                    )

                elif message == "done":

                    self._finish_loading(data)

        except queue.Empty:
            pass

        self.root.after(
            100,
            self._poll_worker,
        )

    def _set_controls_enabled(self, loaded):

        self.folder_button.configure(
            state=tk.NORMAL
        )

        self.checkpoint_button.configure(
            state=tk.NORMAL
        )

        self.sequence_box.configure(
            state="readonly"
        )

        self.play_button.configure(
            state=tk.NORMAL if loaded else tk.DISABLED
        )

        self.frame_scale.configure(
            state=tk.NORMAL if loaded else tk.DISABLED
        )

    def _finish_loading(self, data):

        self.loading = False

        self.prediction = data["prediction"]
        self.target = data["target"]
        self.tri_ok = data.get("tri_ok")

        self.keypoints = data["keypoints"]
        self.scores = data["scores"]
        self.valid = data["valid"]

        # Only fall back to the sequence's calibration when no explicit
        # --calib was loaded; otherwise live mode must keep using the
        # real rig (a sequence's synthetic K would corrupt every ray).
        if self.calib_path is None:
            cam = np.load(self.sequence_path / "cameras.npz")
            self.live_k = (cam["K_views"].astype(np.float32)
                           if "K_views" in cam.files
                           else np.stack([cam["K"].astype(np.float32)] * NUM_VIEWS))
            self.live_dist = (
                cam["dist_views"].astype(np.float32)
                if "dist_views" in cam.files else None
            )
            self.camera_c2w = data["c2w"]
            self.camera_k = data["K"]
        self.joints3d = data["joints"]

        self.frame_count = data["frame_count"]
        self.frame_index = 0

        self.image_cache.clear()
        self._reset_gui_fps()

        self._set_controls_enabled(True)

        self.frame_scale.configure(
            to=max(0, self.frame_count - 1)
        )

        # Triangulation leaves joints seen in <2 views as NaN; score
        # MPJPE over the joints that were actually recovered.
        finite = np.isfinite(self.prediction).all(axis=-1) \
            & np.isfinite(self.target).all(axis=-1)
        mpjpe = (
            np.linalg.norm(
                self.prediction[finite] - self.target[finite],
                axis=-1,
            ).mean() * 1000
            if finite.any() else float("nan")
        )

        detection_rate = self.valid.mean() * 100

        status = (
            f"{self.sequence_path.name} | "
            f"{self.frame_count} frames | "
            f"MPJPE: {mpjpe:.1f} mm | "
            f"2D detection: {detection_rate:.1f}%"
        )
        if self.triangulate and self.tri_ok is not None:
            status += (
                f" | Triangulation | "
                f"joints recovered: {self.tri_ok.mean() * 100:.1f}%"
            )

        self.status.config(text=status)

        if self.show_3d_plot.get():
            self._initialize_plot()

        self.set_frame(0)

    # =========================================================
    # 2D visualization
    # =========================================================

    def _draw_2d_points(self, img, kpts, scores):

        h, w = img.shape[:2]

        scale = IMAGE_HEIGHT / h

        display_w = max(
            1,
            int(round(w * scale)),
        )

        display = cv2.resize(
            img,
            (display_w, IMAGE_HEIGHT),
            interpolation=cv2.INTER_LINEAR,
        )

        if kpts is None or scores is None:
            return display

        points = np.asarray(
            kpts,
            dtype=np.float32,
        ) * scale

        scores = np.asarray(
            scores,
            dtype=np.float32,
        )

        for i in range(NUM_JOINTS):

            score = float(scores[i])

            if score < self.threshold:
                continue

            x, y = points[i]

            if not np.isfinite(x) or not np.isfinite(y):
                continue

            px = int(x)
            py = int(y)

            if not (0 <= px < display_w and 0 <= py < IMAGE_HEIGHT):
                continue

            cv2.circle(
                display,
                (px, py),
                3,
                (0, 255, 0),
                -1,
                cv2.LINE_AA,
            )

            cv2.putText(
                display,
                f"{i}:{score:.2f}",
                (px + 5, py - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

        return display

    def _show_camera_images(self, frame):

        for view in range(NUM_VIEWS):

            image_path = (
                self.sequence_path
                / f"view{view}"
                / f"{frame:06d}.png"
            )

            img = cv2.imread(
                str(image_path),
                cv2.IMREAD_COLOR,
            )

            if img is None:

                self.image_labels[view].configure(
                    image="",
                    text=f"Missing image\n{frame:06d}.png",
                )

                self.image_refs[view] = None

                continue

            display = self._draw_2d_points(
                img,
                self.keypoints[view, frame],
                self.scores[view, frame],
            )

            display = cv2.cvtColor(
                display,
                cv2.COLOR_BGR2RGB,
            )

            photo = ImageTk.PhotoImage(
                Image.fromarray(display)
            )

            self.image_labels[view].configure(
                image=photo,
                text="",
            )

            self.image_refs[view] = photo

    # =========================================================
    # live camera visibility
    # =========================================================

    def toggle_camera_images(self):

        if self.show_camera_images.get():

            options = {"fill": tk.X, "padx": 8, "pady": 4}

            if self.show_3d_plot.get():
                options["before"] = self.plot_frame

            self.image_frame.pack(**options)

        else:

            self.image_frame.pack_forget()

        self.root.update_idletasks()

    # =========================================================
    # 3D plot visibility
    # =========================================================

    def toggle_3d_plot(self):
        if self.show_3d_plot.get():
            self.plot_frame.pack(
                fill=tk.BOTH,
                expand=True,
                padx=8,
                pady=4,
            )

            if self.live_mode and self.live_prediction is not None:
                self._draw_live_3d(self.live_prediction)

            elif self.prediction is not None:
                self._draw_3d(self.frame_index)

        else:
            self.plot_frame.pack_forget()

        self.root.update_idletasks()

    # =========================================================
    # 3D plot
    # =========================================================

    def _initialize_plot(self):
        if self.prediction is None or self.target is None:
            return

        self.plot_initialized = True

    def _update_skeleton(self, points, scatter=None, lines=None):
        # No longer needed. OpenGL draws the skeleton directly.
        pass

    def _draw_3d(self, frame):
        if not self.show_3d_plot.get():
            return

        if self.prediction is None:
            return

        pred = self.prediction[frame]

        gt = None

        if self.show_ground_truth.get() and self.target is not None:
            gt = self.target[frame]

        self.gl_view.set_pose(
            prediction=pred,
            ground_truth=gt,
            show_ground_truth=self.show_ground_truth.get(),
        )

    def _draw_live_3d(self, points):
        if not self.show_3d_plot.get():
            return

        self.gl_view.set_pose(
            prediction=points,
            ground_truth=None,
            show_ground_truth=False,
        )
    # =========================================================
    # Frame control
    # =========================================================

    def set_frame(self, frame):

        if self.live_mode:
            return

        if self.frame_count == 0:
            return

        self.frame_index = int(frame) % self.frame_count

        self.updating_slider = True

        try:

            self.frame_scale.set(
                self.frame_index
            )

        finally:

            self.updating_slider = False

        self.frame_label.config(
            text=f"Frame {self.frame_index + 1} / {self.frame_count}"
        )

        self._show_camera_images(
            self.frame_index
        )

        self._draw_3d(
            self.frame_index
        )

        self._update_gui_fps()

    def on_slider(self, value):

        if (
            self.frame_count == 0
            or self.loading
            or self.updating_slider
            or self.live_mode
        ):
            return

        new_frame = min(
            self.frame_count - 1,
            max(0, int(float(value))),
        )

        if new_frame == self.frame_index:
            return

        self.frame_index = new_frame

        self.frame_label.config(
            text=f"Frame {self.frame_index + 1} / {self.frame_count}"
        )

        self._show_camera_images(
            self.frame_index
        )

        self._draw_3d(
            self.frame_index
        )

        self._update_gui_fps()

    def update_frame(self):

        if self.live_mode:
            return

        if self.frame_count:
            self._draw_3d(
                self.frame_index
            )

    # =========================================================
    # Dataset playback
    # =========================================================

    def toggle_play(self):

        if self.live_mode:
            return

        if self.playing:

            self.stop_playback()
            return

        if self.loading or self.frame_count == 0:
            return

        self.playing = True

        self.play_button.config(
            text="Pause"
        )

        self.next_frame_time = time.perf_counter()

        self._advance()

    def _advance(self):

        if not self.playing:
            return

        now = time.perf_counter()

        try:

            fps = max(
                1.0,
                min(120.0, float(self.fps.get())),
            )

        except (ValueError, tk.TclError):

            fps = 30.0

        interval = 1.0 / fps

        if now >= self.next_frame_time:

            self.set_frame(
                self.frame_index + 1
            )

            self.next_frame_time += interval

            if now - self.next_frame_time > interval:
                self.next_frame_time = now + interval

        remaining = max(
            1,
            int(
                (self.next_frame_time - time.perf_counter())
                * 1000
            ),
        )

        self.after_id = self.root.after(
            remaining,
            self._advance,
        )

    def stop_playback(self):

        self.playing = False

        self.play_button.config(
            text="Play"
        )

        if self.after_id is not None:

            self.root.after_cancel(
                self.after_id
            )

            self.after_id = None

    # =========================================================
    # Live camera control
    # =========================================================

    def start_live_cameras(self):

        if self.loading:

            messagebox.showwarning(
                "Please wait",
                "Wait until sequence processing finishes.",
            )

            return

        if self.pose_model is None or (
            not self.triangulate and self.model is None
        ):

            messagebox.showwarning(
                "Models required",
                "The 2D pose model is required"
                + ("" if self.triangulate
                    else " and a 3D model is required."),
            )

            return

        if self.live_k is None or self.camera_c2w is None:

            messagebox.showwarning(
                "Calibration required",
                "Load a calibration first (python visualize.py "
                "--calib rig/my_rig, or load a dataset sequence "
                "as a fallback). Live mode uses its cameras.npz.",
            )

            return

        try:

            indices = [
                int(var.get())
                for var in self.live_camera_vars
            ]

            width = int(self.live_width.get())
            height = int(self.live_height.get())
            skip = max(1, int(self.live_skip.get()))

            if width < 64 or height < 64:

                raise ValueError(
                    "Crop dimensions must be at least 64."
                )

        except (ValueError, tk.TclError) as exc:

            messagebox.showerror(
                "Invalid camera settings",
                str(exc),
            )

            return

        self.stop_playback()

        self.stop_live_cameras()

        self.live_indices = indices

        self.live_states = [
            {} for _ in range(NUM_VIEWS)
        ]

        self.live_results = [None] * NUM_VIEWS
        self.live_infer_ms = [0.0] * NUM_VIEWS

        self.live_tick = 0

        self.live_skip_value = skip
        self.live_crop_width = width
        self.live_crop_height = height

        self.live_prediction = None

        self.saved_prediction = self.prediction
        # Facing mode needs a reference sequence; without one, fall
        # back to the calibrated cameras.
        if self.joints3d is not None:
            body = self.joints3d[:, 0] - self.joints3d[:, [15, 16]].mean(axis=1)
            upright = int(np.argmax(np.abs(body).max(axis=1)))
            self.facing_c2w = make_facing_c2w(
                self.joints3d, upright, self.camera_c2w
            )
        else:
            self.facing_c2w = self.camera_c2w
        # Open each unique camera only once.
        # Duplicate selections share the same capture object.
        try:

            for index in set(indices):

                self.live_cameras[index] = LatestFrame(index)

        except Exception as exc:

            self.stop_live_cameras()

            messagebox.showerror(
                "Camera error",
                str(exc),
            )

            return

        self.live_mode = True

        self.live_start_button.configure(
            state=tk.DISABLED
        )

        self.live_stop_button.configure(
            state=tk.NORMAL
        )

        self._reset_gui_fps()

        self.status.config(
            text=(
                f"Live cameras: {indices} | "
                f"Crop: {width}x{height} | "
                f"Grayscale: {self.live_grayscale.get()}"
            )
        )

        self.live_info_label.config(
            text=(
                f"Live: {indices} | "
                f"Inference every {skip} GUI frames"
            )
        )

        self._camera_tick()

    def stop_live_cameras(self):

        self.live_mode = False

        if self.live_after_id is not None:

            try:

                self.root.after_cancel(
                    self.live_after_id
                )

            except tk.TclError:
                pass

            self.live_after_id = None

        for camera in self.live_cameras.values():
            camera.release()

        self.live_cameras.clear()

        self.live_start_button.configure(
            state=tk.NORMAL
        )

        self.live_stop_button.configure(
            state=tk.DISABLED
        )

        if self.saved_prediction is not None:

            self.prediction = self.saved_prediction
            self.saved_prediction = None

        self.live_prediction = None

        self.live_info_label.config(
            text="Live cameras stopped."
        )

        if self.frame_count > 0:
            self.set_frame(self.frame_index)

    # =========================================================
    # Live camera processing
    # =========================================================

    def _camera_tick(self):

        if not self.live_mode:
            return

        start_time = time.perf_counter()

        # Snapshot every physical camera exactly once.
        # Duplicate views receive the same captured frame.
        frames = {
            index: camera.get_frame()
            for index, camera in self.live_cameras.items()
        }

        panels = []

        keypoints = np.zeros(
            (NUM_VIEWS, 1, NUM_JOINTS, 2),
            dtype=np.float32,
        )

        scores = np.zeros(
            (NUM_VIEWS, 1, NUM_JOINTS),
            dtype=np.float32,
        )

        valid = np.zeros(
            (NUM_VIEWS, 1),
            dtype=bool,
        )

        camera_k = np.zeros(
            (NUM_VIEWS, 3, 3),
            dtype=np.float32,
        )

        run_inference = (
            self.live_tick % self.live_skip_value == 0
        )

        for view, index in enumerate(self.live_indices):

            frame = frames.get(index)

            if frame is None:

                display_width = max(
                    1,
                    int(
                        IMAGE_HEIGHT
                        * self.live_crop_width
                        / self.live_crop_height
                    ),
                )

                display = np.zeros(
                    (
                        IMAGE_HEIGHT,
                        display_width,
                        3,
                    ),
                    dtype=np.uint8,
                )

                cv2.putText(
                    display,
                    f"Waiting for camera {index}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

                panels.append(display)

                camera_k[view] = self.live_k[view]

                continue

            # Centre-crop to the calibration's 640x480 coordinates and
            # undistort (no-op when the rig has no distortion model).
            base_dist = (
                self.live_dist[view] if self.live_dist is not None else None
            )
            base_img, base_k = undistort_to_base(
                frame, self.live_k[view], base_dist)

            img, x0, y0, scale_x, scale_y = crop_camera_frame(
                base_img,
                self.live_crop_width,
                self.live_crop_height,
                self.live_grayscale.get(),
            )

            # Adjust the intrinsics for this crop and resize.
            camera_k[view] = adjust_intrinsics(
                base_k,
                x0,
                y0,
                scale_x,
                scale_y,
            )

            # Run inference independently for every view.
            if (
                run_inference
                or self.live_results[view] is None
            ):

                infer_start = time.perf_counter()

                kpts, conf = process_image(
                    self.pose_model,
                    img,
                    threshold=self.threshold,
                    state=self.live_states[view],
                    det_interval=self.det_interval,
                )

                self.live_infer_ms[view] = (
                    time.perf_counter() - infer_start
                ) * 1000

                self.live_results[view] = (
                    kpts,
                    conf,
                )

            kpts, conf = self.live_results[view]

            if (
                kpts is not None
                and conf is not None
                and np.asarray(kpts).shape == (NUM_JOINTS, 2)
                and np.asarray(conf).shape == (NUM_JOINTS,)
            ):

                keypoints[view, 0] = np.nan_to_num(
                    np.asarray(
                        kpts,
                        dtype=np.float32,
                    ),
                    nan=0.0,
                )

                scores[view, 0] = np.clip(
                    np.nan_to_num(
                        np.asarray(
                            conf,
                            dtype=np.float32,
                        )
                    ),
                    0.0,
                    1.0,
                )

                valid[view, 0] = True

            display = self._draw_2d_points(
                img,
                kpts,
                conf,
            )

            cv2.putText(
                display,
                f"View {view} Cam {index}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

            cv2.putText(
                display,
                f"Pose: {self.live_infer_ms[view]:.1f} ms",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

            panels.append(display)

        # -----------------------------------------------------
        # 3D inference
        # -----------------------------------------------------

        if run_inference:

            if self.triangulate:
                # Classical triangulation of this tick's 2D detections.
                # Uses the real rig (camera_k was adjusted for the
                # crop/undistort above); facing_c2w is a synthetic
                # model-only trick and must not be used here.
                points, _ok = triangulate_pose(
                    keypoints[:, 0],
                    scores[:, 0],
                    valid[:, 0],
                    camera_k,
                    self.camera_c2w,
                    threshold=self.threshold,
                )
                self.live_prediction = pelvis_center(points, _ok)
            else:
                features = make_live_ray_features(
                    keypoints,
                    scores,
                    valid,
                    camera_k,
                    self.facing_c2w if (self.live_facing.get()
                                         and self.facing_c2w is not None)
                    else self.camera_c2w,
                )

                batch = torch.from_numpy(
                    np.ascontiguousarray(features)
                ).to(
                    self.device,
                    non_blocking=True,
                )

                with torch.inference_mode():

                    prediction = self.model(batch)

                self.live_prediction = (
                    prediction[0]
                    .detach()
                    .cpu()
                    .numpy()
                )

                del batch
                del prediction

        # -----------------------------------------------------
        # Display camera images
        # -----------------------------------------------------

        for view, display in enumerate(panels):

            display = cv2.cvtColor(
                display,
                cv2.COLOR_BGR2RGB,
            )

            photo = ImageTk.PhotoImage(
                Image.fromarray(display)
            )

            self.image_labels[view].configure(
                image=photo,
                text="",
            )

            self.image_refs[view] = photo

        # -----------------------------------------------------
        # Display 3D
        # -----------------------------------------------------

        if (
            self.live_prediction is not None
            and self.show_3d_plot.get()
        ):

            self._draw_live_3d(
                self.live_prediction
            )

        self.live_tick += 1

        self._update_gui_fps()

        elapsed = time.perf_counter() - start_time

        delay = max(
            1,
            int(
                max(
                    0.0,
                    1.0 / 30.0 - elapsed,
                ) * 1000
            ),
        )

        self.live_after_id = self.root.after(
            delay,
            self._camera_tick,
        )

    # =========================================================
    # Cleanup
    # =========================================================

    def close(self):

        self.stop_playback()
        self.stop_live_cameras()

        self.root.destroy()


# =============================================================
# Main
# =============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Multi-view 2D-to-3D pose viewer."
    )

    parser.add_argument(
        "--data",
        default="data",
    )

    parser.add_argument(
        "--calib",
        default=None,
        help="Calibration folder (cameras.npz) for live mode, "
             "e.g. rig/my_rig. Independent of --data.",
    )

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/best_model.pth",
    )

    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    parser.add_argument(
        "--pose-device",
        default="cuda",
        choices=["cuda", "cpu"],
    )

    parser.add_argument(
        "--det-interval",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.3,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Maximum frames to process; 0 means all frames.",
    )

    parser.add_argument(
        "--image-cache",
        type=int,
        default=60,
    )

    parser.add_argument(
        "--triangulate",
        action="store_true",
        help="Skip the trained 3D model; recover 3D joints by "
             "classical triangulation of the 2D detections using the "
             "camera calibration. No checkpoint is loaded.",
    )

    args = parser.parse_args()

    root = tk.Tk()

    data_path = Path(args.data)

    initial_data = (
        str(data_path.parent)
        if (data_path / "cameras.npz").exists()
        else str(data_path)
    )

    app = PoseViewer(
        root=root,
        data_dir=initial_data,
        checkpoint_path=args.checkpoint,
        device_name=args.device,
        pose_device=args.pose_device,
        det_interval=args.det_interval,
        threshold=args.threshold,
        batch_size=args.batch_size,
        max_frames=args.max_frames,
        image_cache_size=args.image_cache,
        calib_path=args.calib,
        triangulate=args.triangulate,
    )

    def has_view_images(folder: Path) -> bool:
        return any(
            d.is_dir() and d.name.startswith("view")
            and any(d.glob("*.png"))
            for d in folder.iterdir()
        ) if folder.is_dir() else False

    if (data_path / "cameras.npz").exists() and not has_view_images(data_path):
        # Calibration-only folder (e.g. rig/my_rig): use it as the live
        # calibration instead of running an empty sequence load.
        app.load_calibration(data_path)
    elif (data_path / "cameras.npz").exists():

        app._set_sequence_names(
            [data_path.name]
        )

        app.sequence_var.set(
            data_path.name
        )

        app.load_sequence(data_path)

    root.mainloop()


if __name__ == "__main__":
    main()
