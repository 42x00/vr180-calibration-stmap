#!/usr/bin/env python3
"""
Calibrate a DIY VR180 stereo fisheye rig from ChArUco video.

This script estimates:
  - K: a 3x3 pinhole camera matrix for each fisheye lens.
  - D: OpenCV fisheye distortion coefficients [k1, k2, k3, k4].
  - R, T: the rigid transform between the left and right cameras.

OpenCV's stereo convention is:
    X_right = R * X_left + T

The ChArUco board lies on the Z=0 plane in board coordinates. With the default
squareLength=1.0, translation outputs are in "square length" units. If you want
T in meters, set --square-length to the physical square size in meters.

Example:
    python calibrate_vr180.py --input stereo_video.mp4 --layout sbs \
        --frame-step 10 --output calibration.yaml

    python calibrate_vr180.py --left left.mp4 --right right.mp4 \
        --frame-step 10 --output calibration.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


DICT_NAME = "DICT_6X6_250"


@dataclass
class VideoInfo:
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int


@dataclass
class Detection:
    corners: np.ndarray
    ids: np.ndarray
    marker_count: int
    method: str
    error: str | None = None

    @property
    def corner_count(self) -> int:
        return int(self.ids.size)


@dataclass
class AcceptedFrame:
    frame_index: int
    left_ids: np.ndarray
    left_corners: np.ndarray
    right_ids: np.ndarray
    right_corners: np.ndarray
    shared_ids: np.ndarray
    shared_left_corners: np.ndarray
    shared_right_corners: np.ndarray


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def fail(message: str) -> None:
    raise RuntimeError(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fisheye stereo calibration for a side-by-side VR180 camera using a ChArUco board."
    )

    input_group = parser.add_argument_group("inputs")
    input_group.add_argument("--input", type=Path, help="Single side-by-side stereo video.")
    input_group.add_argument("--left", type=Path, help="Left camera video for dual-file capture.")
    input_group.add_argument("--right", type=Path, help="Right camera video for dual-file capture.")
    input_group.add_argument(
        "--layout",
        choices=["sbs"],
        default="sbs",
        help="Layout for --input. Currently only side-by-side is supported.",
    )

    board_group = parser.add_argument_group("board")
    board_group.add_argument("--squares-x", type=int, default=14, help="ChArUco board columns in squares.")
    board_group.add_argument("--squares-y", type=int, default=10, help="ChArUco board rows in squares.")
    board_group.add_argument("--square-length", type=float, default=1.0, help="Square side length in chosen units.")
    board_group.add_argument("--marker-length", type=float, default=0.7, help="ArUco marker side length in same units.")
    board_group.add_argument(
        "--display-width",
        type=int,
        default=1920,
        help="Resolution width of the displayed board image. Stored as metadata only.",
    )
    board_group.add_argument(
        "--display-height",
        type=int,
        default=1080,
        help="Resolution height of the displayed board image. Stored as metadata only.",
    )
    board_group.add_argument(
        "--object-aspect",
        choices=["square", "display"],
        default="square",
        help=(
            "Physical ChArUco corner spacing model. Use 'display' when a 14x10 board image was "
            "stretched full-screen onto a 16:9 monitor; use 'square' when the board cells were "
            "displayed as true squares with padding/margins."
        ),
    )
    board_group.add_argument(
        "--min-corners",
        type=int,
        default=20,
        help="Minimum shared ChArUco corners required to accept a frame pair.",
    )
    board_group.add_argument(
        "--min-accepted-frames",
        type=int,
        default=8,
        help="Minimum accepted frame pairs required before calibration will run.",
    )

    sampling_group = parser.add_argument_group("sampling")
    sampling_group.add_argument("--frame-step", type=int, default=10, help="Process every Nth synchronized frame pair.")
    sampling_group.add_argument("--start-frame", type=int, default=0, help="First frame index to consider.")
    sampling_group.add_argument("--max-pairs", type=int, default=0, help="Stop after this many sampled pairs. 0 means all.")

    calib_group = parser.add_argument_group("calibration")
    calib_group.add_argument("--output", type=Path, default=Path("calibration.yaml"), help="Output .yaml/.yml or .json file.")
    calib_group.add_argument(
        "--fisheye-check-cond",
        action="store_true",
        help="Enable cv2.fisheye.CALIB_CHECK_COND. Useful for diagnostics, but it can reject difficult datasets.",
    )
    calib_group.add_argument(
        "--allow-skew",
        action="store_true",
        help="Do not fix camera matrix skew. Most cameras should leave skew fixed.",
    )
    calib_group.add_argument(
        "--stereo-refine-intrinsics",
        action="store_true",
        help="Let stereoCalibrate adjust K/D. Default keeps intrinsics fixed after monocular calibration.",
    )

    debug_group = parser.add_argument_group("debug outputs")
    debug_group.add_argument(
        "--debug-dir",
        type=Path,
        default=None,
        help="Folder for drawn detections, reports, and previews. Defaults to <output stem>_debug.",
    )
    debug_group.add_argument(
        "--debug-sample-limit",
        type=int,
        default=50,
        help="Maximum accepted frame pairs to save with drawn ChArUco detections.",
    )
    debug_group.add_argument(
        "--undistort-previews",
        type=int,
        default=8,
        help="Number of accepted frame pairs to save as undistortion previews. Use 0 to disable.",
    )
    debug_group.add_argument(
        "--preview-balance",
        type=float,
        default=0.0,
        help="Balance for fisheye preview new camera matrix. 0 crops more, 1 keeps more FOV.",
    )
    debug_group.add_argument(
        "--preview-fov-scale",
        type=float,
        default=1.0,
        help="FOV scale for fisheye undistortion previews.",
    )

    args = parser.parse_args()

    if args.input and (args.left or args.right):
        parser.error("Use either --input for side-by-side video or --left/--right for dual videos, not both.")
    if args.input is None and not (args.left and args.right):
        parser.error("Provide either --input or both --left and --right.")
    if bool(args.left) != bool(args.right):
        parser.error("--left and --right must be provided together.")
    if args.frame_step <= 0:
        parser.error("--frame-step must be positive.")
    if args.start_frame < 0:
        parser.error("--start-frame must be non-negative.")
    if args.min_corners < 4:
        parser.error("--min-corners must be at least 4.")
    if args.min_accepted_frames < 3:
        parser.error("--min-accepted-frames must be at least 3.")
    if args.squares_x < 2 or args.squares_y < 2:
        parser.error("ChArUco board must have at least 2 squares in each direction.")
    if args.square_length <= 0 or args.marker_length <= 0:
        parser.error("--square-length and --marker-length must be positive.")
    if args.marker_length >= args.square_length:
        parser.error("--marker-length should be smaller than --square-length.")
    if args.display_width <= 0 or args.display_height <= 0:
        parser.error("--display-width and --display-height must be positive.")
    if not (0.0 <= args.preview_balance <= 1.0):
        parser.error("--preview-balance must be in [0, 1].")
    if args.preview_fov_scale <= 0:
        parser.error("--preview-fov-scale must be positive.")

    return args


def open_video(path: Path, label: str) -> tuple[cv2.VideoCapture, VideoInfo]:
    if not path.exists():
        fail(f"{label} video does not exist: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        fail(f"Could not open {label} video: {path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if width <= 0 or height <= 0:
        cap.release()
        fail(f"Could not read valid dimensions for {label} video: {path}")

    return cap, VideoInfo(path=path, width=width, height=height, fps=fps, frame_count=frame_count)


def make_charuco_board(squares_x: int, squares_y: int, square_length: float, marker_length: float):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)

    if hasattr(cv2.aruco, "CharucoBoard"):
        try:
            board = cv2.aruco.CharucoBoard((squares_x, squares_y), square_length, marker_length, dictionary)
        except TypeError:
            board = cv2.aruco.CharucoBoard_create(squares_x, squares_y, square_length, marker_length, dictionary)
    elif hasattr(cv2.aruco, "CharucoBoard_create"):
        board = cv2.aruco.CharucoBoard_create(squares_x, squares_y, square_length, marker_length, dictionary)
    else:
        fail("This OpenCV build does not include cv2.aruco.CharucoBoard.")

    return dictionary, board


def get_board_corners(board) -> np.ndarray:
    if hasattr(board, "getChessboardCorners"):
        corners = board.getChessboardCorners()
    elif hasattr(board, "chessboardCorners"):
        corners = board.chessboardCorners
    else:
        fail("Could not access ChArUco board chessboard corners from this OpenCV build.")

    corners = np.asarray(corners, dtype=np.float64).reshape(-1, 3)
    if corners.size == 0:
        fail("ChArUco board returned no chessboard corners.")
    return corners


def apply_object_aspect(
    board_corners: np.ndarray,
    object_aspect: str,
    display_width: int,
    display_height: int,
    squares_x: int,
    squares_y: int,
) -> tuple[np.ndarray, dict]:
    """Return physical object points for calibration.

    ChArUco detection needs a normal OpenCV CharucoBoard, but calibration needs
    physical board coordinates. If a square-board image was stretched to fill a
    16:9 display, adjacent ChArUco corners are no longer equally spaced in X and
    Y on the real monitor plane. The camera model sees that anisotropic board,
    so the object points must use the same X/Y pitch ratio.
    """
    if object_aspect == "square":
        metadata = {
            "mode": "square",
            "x_pitch_per_square_length": 1.0,
            "y_pitch_per_square_length": 1.0,
        }
        return board_corners.copy(), metadata

    x_pitch = display_width / float(squares_x)
    y_pitch = display_height / float(squares_y)
    x_scale = x_pitch / y_pitch
    adjusted = board_corners.copy()
    adjusted[:, 0] *= x_scale
    metadata = {
        "mode": "display",
        "x_pitch_per_square_length": float(x_scale),
        "y_pitch_per_square_length": 1.0,
        "display_cell_pixel_pitch": [float(x_pitch), float(y_pitch)],
        "explanation": (
            "Object points use rectangular cell spacing because the board image fills "
            "the display resolution."
        ),
    }
    return adjusted, metadata


def make_detector_parameters():
    if hasattr(cv2.aruco, "DetectorParameters"):
        params = cv2.aruco.DetectorParameters()
    else:
        params = cv2.aruco.DetectorParameters_create()

    if hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return params


class CharucoFinder:
    def __init__(self, squares_x: int, squares_y: int, square_length: float, marker_length: float) -> None:
        self.dictionary, self.board = make_charuco_board(squares_x, squares_y, square_length, marker_length)
        self.board_corners = get_board_corners(self.board)
        self.detector_params = make_detector_parameters()
        self.modern_detector = None

        if hasattr(cv2.aruco, "CharucoDetector"):
            try:
                self.modern_detector = cv2.aruco.CharucoDetector(self.board)
            except Exception as exc:  # pragma: no cover - depends on OpenCV build quirks
                log(f"Modern CharucoDetector unavailable at runtime, using fallback detector: {exc}")
                self.modern_detector = None

    def detect(self, image: np.ndarray) -> Detection:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

        if self.modern_detector is not None:
            try:
                charuco_corners, charuco_ids, marker_corners, marker_ids = self.modern_detector.detectBoard(gray)
                corners, ids = normalize_charuco(charuco_corners, charuco_ids)
                return Detection(
                    corners=corners,
                    ids=ids,
                    marker_count=0 if marker_ids is None else int(len(marker_ids)),
                    method="CharucoDetector",
                )
            except Exception as exc:
                # Fall through to the older detector path. Some OpenCV builds expose
                # CharucoDetector but fail with older board objects.
                modern_error = str(exc)
        else:
            modern_error = None

        try:
            marker_corners, marker_ids, rejected = cv2.aruco.detectMarkers(
                gray, self.dictionary, parameters=self.detector_params
            )
        except Exception as exc:
            return Detection(empty_points_2d(), empty_ids(), 0, "detectMarkers", str(exc))

        marker_count = 0 if marker_ids is None else int(len(marker_ids))
        if marker_ids is None or marker_count == 0:
            error = "no ArUco markers detected"
            if modern_error:
                error += f"; modern detector error: {modern_error}"
            return Detection(empty_points_2d(), empty_ids(), 0, "detectMarkers", error)

        try:
            if hasattr(cv2.aruco, "refineDetectedMarkers"):
                refined = cv2.aruco.refineDetectedMarkers(
                    gray, self.board, marker_corners, marker_ids, rejected
                )
                if isinstance(refined, tuple) and len(refined) >= 2:
                    marker_corners, marker_ids = refined[0], refined[1]
        except Exception:
            # Refinement is helpful but not required for calibration.
            pass

        try:
            _, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
                marker_corners, marker_ids, gray, self.board
            )
            corners, ids = normalize_charuco(charuco_corners, charuco_ids)
            return Detection(corners=corners, ids=ids, marker_count=marker_count, method="fallback")
        except Exception as exc:
            return Detection(empty_points_2d(), empty_ids(), marker_count, "fallback", str(exc))


def empty_points_2d() -> np.ndarray:
    return np.empty((0, 2), dtype=np.float64)


def empty_ids() -> np.ndarray:
    return np.empty((0,), dtype=np.int32)


def normalize_charuco(corners, ids) -> tuple[np.ndarray, np.ndarray]:
    if corners is None or ids is None:
        return empty_points_2d(), empty_ids()

    corners_array = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    ids_array = np.asarray(ids, dtype=np.int32).reshape(-1)

    if corners_array.shape[0] != ids_array.shape[0]:
        n = min(corners_array.shape[0], ids_array.shape[0])
        corners_array = corners_array[:n]
        ids_array = ids_array[:n]

    valid = ids_array >= 0
    corners_array = corners_array[valid]
    ids_array = ids_array[valid]

    if ids_array.size == 0:
        return empty_points_2d(), empty_ids()

    order = np.argsort(ids_array)
    return corners_array[order], ids_array[order]


def points_for_ids(board_corners: np.ndarray, ids: np.ndarray, image_corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if ids.size != image_corners.shape[0]:
        fail("Internal error: ChArUco id count does not match image corner count.")
    if np.max(ids) >= board_corners.shape[0]:
        fail("Detected ChArUco corner id is outside the board corner table.")

    object_points = board_corners[ids].astype(np.float64, copy=False)
    image_points = image_corners.astype(np.float64, copy=False)
    return object_points, image_points


def select_ids(ids: np.ndarray, corners: np.ndarray, wanted_ids: np.ndarray) -> np.ndarray:
    index_by_id = {int(id_value): i for i, id_value in enumerate(ids.tolist())}
    return np.asarray([corners[index_by_id[int(id_value)]] for id_value in wanted_ids], dtype=np.float64)


def choose_stereo_subset(
    accepted: list[AcceptedFrame],
    min_corners: int,
    min_frames: int,
) -> tuple[list[AcceptedFrame], np.ndarray]:
    """Pick frames and ChArUco IDs with a constant stereo point layout.

    cv2.fisheye.stereoCalibrate is much happier when every stereo view has the
    same number of object/image points. For each candidate seed frame, greedily
    add other frames while preserving at least min_corners IDs visible in every
    selected frame. The score favors more frames first, then more shared IDs.
    """
    if not accepted:
        return [], empty_ids()

    candidates = sorted(accepted, key=lambda frame: frame.shared_ids.size, reverse=True)
    best_frames: list[AcceptedFrame] = []
    best_ids = empty_ids()
    best_score = (-1, -1)

    for seed in candidates:
        common = set(map(int, seed.shared_ids.tolist()))
        group = [seed]

        others = [frame for frame in candidates if frame is not seed]
        others.sort(
            key=lambda frame: (
                len(common.intersection(map(int, frame.shared_ids.tolist()))),
                int(frame.shared_ids.size),
            ),
            reverse=True,
        )

        for frame in others:
            next_common = common.intersection(map(int, frame.shared_ids.tolist()))
            if len(next_common) >= min_corners:
                common = next_common
                group.append(frame)

        common_ids = np.asarray(sorted(common), dtype=np.int32)
        score = (len(group), int(common_ids.size))
        if len(group) >= min_frames and common_ids.size >= min_corners and score > best_score:
            best_score = score
            best_frames = sorted(group, key=lambda frame: frame.frame_index)
            best_ids = common_ids

    return best_frames, best_ids


def iter_frame_pairs(args: argparse.Namespace) -> Iterable[tuple[int, np.ndarray, np.ndarray, dict]]:
    if args.input:
        cap, info = open_video(args.input, "side-by-side")
        try:
            log(
                f"Opened SBS video {info.path.name}: {info.width}x{info.height}, "
                f"{info.fps:.3f} fps, {info.frame_count or 'unknown'} frames"
            )
            if info.width < 2:
                fail("SBS video is too narrow to split.")
            if info.width % 2 != 0:
                log("Warning: SBS video width is odd; the right half will be one pixel wider.")

            if args.start_frame:
                cap.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)

            sampled = 0
            frame_index = args.start_frame
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if (frame_index - args.start_frame) % args.frame_step == 0:
                    mid = frame.shape[1] // 2
                    left = frame[:, :mid].copy()
                    right = frame[:, mid:].copy()
                    meta = {"source": str(info.path), "mode": "sbs"}
                    yield frame_index, left, right, meta
                    sampled += 1
                    if args.max_pairs and sampled >= args.max_pairs:
                        break
                frame_index += 1
        finally:
            cap.release()
    else:
        cap_left, info_left = open_video(args.left, "left")
        cap_right, info_right = open_video(args.right, "right")
        try:
            log(
                f"Opened left video {info_left.path.name}: {info_left.width}x{info_left.height}, "
                f"{info_left.fps:.3f} fps, {info_left.frame_count or 'unknown'} frames"
            )
            log(
                f"Opened right video {info_right.path.name}: {info_right.width}x{info_right.height}, "
                f"{info_right.fps:.3f} fps, {info_right.frame_count or 'unknown'} frames"
            )
            if (info_left.width, info_left.height) != (info_right.width, info_right.height):
                fail(
                    "Left and right videos must have the same frame size for stereo calibration: "
                    f"left={info_left.width}x{info_left.height}, right={info_right.width}x{info_right.height}"
                )

            if abs(info_left.fps - info_right.fps) > 0.01 and info_left.fps and info_right.fps:
                log("Warning: left and right FPS differ; frames are paired by index, not timestamp.")

            if args.start_frame:
                cap_left.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
                cap_right.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)

            sampled = 0
            frame_index = args.start_frame
            while True:
                ok_left, frame_left = cap_left.read()
                ok_right, frame_right = cap_right.read()
                if not (ok_left and ok_right):
                    break
                if (frame_index - args.start_frame) % args.frame_step == 0:
                    meta = {"left_source": str(info_left.path), "right_source": str(info_right.path), "mode": "dual"}
                    yield frame_index, frame_left, frame_right, meta
                    sampled += 1
                    if args.max_pairs and sampled >= args.max_pairs:
                        break
                frame_index += 1
        finally:
            cap_left.release()
            cap_right.release()


def draw_detection(image: np.ndarray, detection: Detection, label: str) -> np.ndarray:
    canvas = image.copy()
    if detection.corner_count:
        cv2.aruco.drawDetectedCornersCharuco(
            canvas,
            detection.corners.reshape(-1, 1, 2).astype(np.float32),
            detection.ids.reshape(-1, 1).astype(np.int32),
            (0, 255, 0),
        )
    cv2.putText(
        canvas,
        f"{label}: {detection.corner_count} ChArUco, {detection.marker_count} markers",
        (18, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def make_dirs(debug_dir: Path) -> dict[str, Path]:
    paths = {
        "root": debug_dir,
        "detections": debug_dir / "detections",
        "previews": debug_dir / "undistort_previews",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def hstack_same_height(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if left.shape[0] == right.shape[0]:
        return np.hstack([left, right])
    target_h = min(left.shape[0], right.shape[0])
    left_w = round(left.shape[1] * target_h / left.shape[0])
    right_w = round(right.shape[1] * target_h / right.shape[0])
    left_small = cv2.resize(left, (left_w, target_h), interpolation=cv2.INTER_AREA)
    right_small = cv2.resize(right, (right_w, target_h), interpolation=cv2.INTER_AREA)
    return np.hstack([left_small, right_small])


def collect_observations(
    args: argparse.Namespace,
    finder: CharucoFinder,
    debug_paths: dict[str, Path],
) -> tuple[list[AcceptedFrame], list[dict], tuple[int, int], list[tuple[int, np.ndarray, np.ndarray]], dict]:
    accepted: list[AcceptedFrame] = []
    rejected: list[dict] = []
    preview_frames: list[tuple[int, np.ndarray, np.ndarray]] = []
    image_size: tuple[int, int] | None = None
    input_meta: dict = {}
    sampled_count = 0
    saved_debug = 0

    for frame_index, left_img, right_img, meta in iter_frame_pairs(args):
        sampled_count += 1
        input_meta = meta

        if left_img.shape[:2] != right_img.shape[:2]:
            rejected.append(
                {
                    "frame_index": frame_index,
                    "reason": "left/right image sizes differ after splitting",
                    "left_corners": 0,
                    "right_corners": 0,
                    "shared_corners": 0,
                    "left_markers": 0,
                    "right_markers": 0,
                }
            )
            continue

        current_size = (int(left_img.shape[1]), int(left_img.shape[0]))
        if image_size is None:
            image_size = current_size
            log(f"Calibration image size per lens: {image_size[0]}x{image_size[1]}")
        elif image_size != current_size:
            rejected.append(
                {
                    "frame_index": frame_index,
                    "reason": f"image size changed from {image_size} to {current_size}",
                    "left_corners": 0,
                    "right_corners": 0,
                    "shared_corners": 0,
                    "left_markers": 0,
                    "right_markers": 0,
                }
            )
            continue

        left_det = finder.detect(left_img)
        right_det = finder.detect(right_img)
        shared_ids = np.intersect1d(left_det.ids, right_det.ids)

        reason_parts = []
        if left_det.error:
            reason_parts.append(f"left detection error: {left_det.error}")
        if right_det.error:
            reason_parts.append(f"right detection error: {right_det.error}")
        if left_det.corner_count < args.min_corners:
            reason_parts.append(f"left has {left_det.corner_count} corners, need {args.min_corners}")
        if right_det.corner_count < args.min_corners:
            reason_parts.append(f"right has {right_det.corner_count} corners, need {args.min_corners}")
        if shared_ids.size < args.min_corners:
            reason_parts.append(f"shared IDs have {shared_ids.size} corners, need {args.min_corners}")

        if reason_parts:
            rejected.append(
                {
                    "frame_index": frame_index,
                    "reason": "; ".join(reason_parts),
                    "left_corners": left_det.corner_count,
                    "right_corners": right_det.corner_count,
                    "shared_corners": int(shared_ids.size),
                    "left_markers": left_det.marker_count,
                    "right_markers": right_det.marker_count,
                }
            )
        else:
            shared_left = select_ids(left_det.ids, left_det.corners, shared_ids)
            shared_right = select_ids(right_det.ids, right_det.corners, shared_ids)
            accepted.append(
                AcceptedFrame(
                    frame_index=frame_index,
                    left_ids=left_det.ids.copy(),
                    left_corners=left_det.corners.copy(),
                    right_ids=right_det.ids.copy(),
                    right_corners=right_det.corners.copy(),
                    shared_ids=shared_ids.copy(),
                    shared_left_corners=shared_left,
                    shared_right_corners=shared_right,
                )
            )

            if saved_debug < args.debug_sample_limit:
                drawn_left = draw_detection(left_img, left_det, "left")
                drawn_right = draw_detection(right_img, right_det, "right")
                combined = hstack_same_height(drawn_left, drawn_right)
                out_path = debug_paths["detections"] / f"frame_{frame_index:06d}_charuco.jpg"
                cv2.imwrite(str(out_path), combined)
                saved_debug += 1

            if len(preview_frames) < args.undistort_previews:
                preview_frames.append((frame_index, left_img.copy(), right_img.copy()))

        if sampled_count % 50 == 0:
            log(
                f"Sampled {sampled_count} frame pairs: accepted {len(accepted)}, rejected {len(rejected)}"
            )

    if image_size is None:
        fail("No frames were read from the input video(s).")

    log(f"Finished detection: sampled {sampled_count}, accepted {len(accepted)}, rejected {len(rejected)}")
    return accepted, rejected, image_size, preview_frames, input_meta


def to_fisheye_points(object_points: list[np.ndarray], image_points: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    obj = [np.asarray(points, dtype=np.float64).reshape(1, -1, 3) for points in object_points]
    img = [np.asarray(points, dtype=np.float64).reshape(1, -1, 2) for points in image_points]
    return obj, img


def build_calibration_sets(
    accepted: list[AcceptedFrame],
    board_corners: np.ndarray,
    stereo_frames: list[AcceptedFrame],
    stereo_ids: np.ndarray,
) -> dict[str, list[np.ndarray]]:
    left_obj = []
    left_img = []
    right_obj = []
    right_img = []
    stereo_obj = []
    stereo_left = []
    stereo_right = []

    for frame in accepted:
        obj_l, img_l = points_for_ids(board_corners, frame.left_ids, frame.left_corners)
        obj_r, img_r = points_for_ids(board_corners, frame.right_ids, frame.right_corners)

        left_obj.append(obj_l)
        left_img.append(img_l)
        right_obj.append(obj_r)
        right_img.append(img_r)

    for frame in stereo_frames:
        img_sl = select_ids(frame.shared_ids, frame.shared_left_corners, stereo_ids)
        img_sr = select_ids(frame.shared_ids, frame.shared_right_corners, stereo_ids)
        obj_s, img_sl = points_for_ids(board_corners, stereo_ids, img_sl)
        _, img_sr = points_for_ids(board_corners, stereo_ids, img_sr)
        stereo_obj.append(obj_s)
        stereo_left.append(img_sl)
        stereo_right.append(img_sr)

    return {
        "left_obj": left_obj,
        "left_img": left_img,
        "right_obj": right_obj,
        "right_img": right_img,
        "stereo_obj": stereo_obj,
        "stereo_left": stereo_left,
        "stereo_right": stereo_right,
    }


def fisheye_flags(args: argparse.Namespace) -> int:
    flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_USE_INTRINSIC_GUESS
    if not args.allow_skew:
        flags |= cv2.fisheye.CALIB_FIX_SKEW
    if args.fisheye_check_cond:
        flags |= cv2.fisheye.CALIB_CHECK_COND
    return flags


def estimate_initial_k(
    object_points_raw: list[np.ndarray],
    image_points_raw: list[np.ndarray],
    image_size: tuple[int, int],
) -> tuple[np.ndarray, float | None]:
    """Use a pinhole calibration as a stable initializer for fisheye calibration.

    OpenCV's fisheye solver is nonlinear. With very wide lenses and a zero K,
    it can converge to a mathematically bad local minimum even when the detected
    ChArUco points are excellent. A regular pinhole calibration is only used
    here to get a plausible focal length and principal point; the final K/D still
    come from cv2.fisheye.calibrate.
    """
    obj = [np.asarray(points, dtype=np.float32).reshape(-1, 3) for points in object_points_raw]
    img = [np.asarray(points, dtype=np.float32).reshape(-1, 2) for points in image_points_raw]

    try:
        rms, K, _, _, _ = cv2.calibrateCamera(
            obj,
            img,
            image_size,
            None,
            None,
            flags=cv2.CALIB_RATIONAL_MODEL,
        )
        return np.asarray(K, dtype=np.float64), float(rms)
    except cv2.error as exc:
        log(f"Warning: pinhole initializer failed, using heuristic K: {exc}")
        width, height = image_size
        focal = 0.28 * max(width, height)
        K = np.array(
            [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        return K, None


def calibrate_one_camera(
    label: str,
    object_points_raw: list[np.ndarray],
    image_points_raw: list[np.ndarray],
    image_size: tuple[int, int],
    args: argparse.Namespace,
) -> dict:
    object_points, image_points = to_fisheye_points(object_points_raw, image_points_raw)
    K, pinhole_rms = estimate_initial_k(object_points_raw, image_points_raw, image_size)
    D = np.zeros((4, 1), dtype=np.float64)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7)

    log(f"Running fisheye calibration for {label} camera with {len(object_points)} views...")
    if pinhole_rms is not None:
        log(f"{label} pinhole initializer RMS: {pinhole_rms:.4f} px")
    try:
        rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
            object_points,
            image_points,
            image_size,
            K,
            D,
            [],
            [],
            fisheye_flags(args),
            criteria,
        )
    except cv2.error as exc:
        fail(f"{label} fisheye calibration failed: {exc}")

    per_frame_rms = compute_reprojection_errors(object_points, image_points, K, D, rvecs, tvecs)
    log(f"{label} RMS reprojection error: {rms:.4f} px")

    return {
        "rms": float(rms),
        "K": K,
        "D": D,
        "rvecs": rvecs,
        "tvecs": tvecs,
        "per_frame_rms": per_frame_rms,
        "pinhole_initializer_rms": pinhole_rms,
    }


def compute_reprojection_errors(
    object_points: list[np.ndarray],
    image_points: list[np.ndarray],
    K: np.ndarray,
    D: np.ndarray,
    rvecs: list[np.ndarray],
    tvecs: list[np.ndarray],
) -> list[float]:
    errors = []
    for obj, img, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
        projected, _ = cv2.fisheye.projectPoints(obj, rvec, tvec, K, D)
        projected_2d = np.asarray(projected, dtype=np.float64).reshape(-1, 2)
        observed_2d = np.asarray(img, dtype=np.float64).reshape(-1, 2)
        residual = projected_2d - observed_2d
        errors.append(float(math.sqrt(np.mean(np.sum(residual * residual, axis=1)))))
    return errors


def stereo_calibrate(
    sets: dict[str, list[np.ndarray]],
    image_size: tuple[int, int],
    left: dict,
    right: dict,
    args: argparse.Namespace,
) -> dict:
    object_points, left_points = to_fisheye_points(sets["stereo_obj"], sets["stereo_left"])
    _, right_points = to_fisheye_points(sets["stereo_obj"], sets["stereo_right"])

    K1 = left["K"].copy()
    D1 = left["D"].copy()
    K2 = right["K"].copy()
    D2 = right["D"].copy()
    R = np.eye(3, dtype=np.float64)
    T = np.zeros((3, 1), dtype=np.float64)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7)

    flags = 0
    if not args.stereo_refine_intrinsics:
        flags |= cv2.fisheye.CALIB_FIX_INTRINSIC
    elif hasattr(cv2.fisheye, "CALIB_USE_INTRINSIC_GUESS"):
        flags |= cv2.fisheye.CALIB_USE_INTRINSIC_GUESS

    mode = "fixed intrinsics" if flags & cv2.fisheye.CALIB_FIX_INTRINSIC else "refining intrinsics"
    log(f"Running fisheye stereo calibration with {len(object_points)} paired views ({mode})...")
    try:
        rms, K1, D1, K2, D2, R, T, rvecs, tvecs = cv2.fisheye.stereoCalibrate(
            object_points,
            left_points,
            right_points,
            K1,
            D1,
            K2,
            D2,
            image_size,
            R,
            T,
            [],
            [],
            flags,
            criteria,
        )
    except cv2.error as exc:
        fail(f"Stereo fisheye calibration failed: {exc}")

    log(f"Stereo RMS reprojection error: {rms:.4f} px")
    return {
        "rms": float(rms),
        "K1": K1,
        "D1": D1,
        "K2": K2,
        "D2": D2,
        "R": R,
        "T": T,
        "rvecs": rvecs,
        "tvecs": tvecs,
        "fixed_intrinsics": not args.stereo_refine_intrinsics,
    }


def write_rejection_report(path: Path, rejected: list[dict]) -> None:
    fields = [
        "frame_index",
        "reason",
        "left_corners",
        "right_corners",
        "shared_corners",
        "left_markers",
        "right_markers",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rejected)


def write_accepted_report(
    path: Path,
    accepted: list[AcceptedFrame],
    left_errors: list[float],
    right_errors: list[float],
    stereo_frame_indices: set[int],
) -> None:
    fields = [
        "frame_index",
        "left_corners",
        "right_corners",
        "shared_corners",
        "used_for_stereo",
        "left_rms_px",
        "right_rms_px",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for frame, left_rms, right_rms in zip(accepted, left_errors, right_errors):
            writer.writerow(
                {
                    "frame_index": frame.frame_index,
                    "left_corners": int(frame.left_ids.size),
                    "right_corners": int(frame.right_ids.size),
                    "shared_corners": int(frame.shared_ids.size),
                    "used_for_stereo": int(frame.frame_index in stereo_frame_indices),
                    "left_rms_px": f"{left_rms:.6f}",
                    "right_rms_px": f"{right_rms:.6f}",
                }
            )


def matrix_to_list(value: np.ndarray) -> list:
    return np.asarray(value, dtype=float).tolist()


def vector_to_list(value: np.ndarray) -> list[float]:
    return np.asarray(value, dtype=float).reshape(-1).tolist()


def write_results(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()

    if suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore

            with path.open("w", encoding="utf-8") as handle:
                yaml.safe_dump(data, handle, sort_keys=False, default_flow_style=False)
            return
        except ModuleNotFoundError:
            log("PyYAML is not installed; writing JSON syntax to the .yaml file. JSON is valid YAML 1.2.")

    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def save_undistortion_previews(
    preview_frames: list[tuple[int, np.ndarray, np.ndarray]],
    image_size: tuple[int, int],
    left: dict,
    right: dict,
    args: argparse.Namespace,
    debug_paths: dict[str, Path],
) -> None:
    if not preview_frames:
        return

    def make_maps(K: np.ndarray, D: np.ndarray):
        new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K,
            D,
            image_size,
            np.eye(3),
            balance=args.preview_balance,
            fov_scale=args.preview_fov_scale,
        )
        map1, map2 = cv2.fisheye.initUndistortRectifyMap(
            K, D, np.eye(3), new_K, image_size, cv2.CV_16SC2
        )
        return map1, map2

    left_map1, left_map2 = make_maps(left["K"], left["D"])
    right_map1, right_map2 = make_maps(right["K"], right["D"])

    for frame_index, left_img, right_img in preview_frames:
        undist_left = cv2.remap(left_img, left_map1, left_map2, interpolation=cv2.INTER_LINEAR)
        undist_right = cv2.remap(right_img, right_map1, right_map2, interpolation=cv2.INTER_LINEAR)
        combined = hstack_same_height(undist_left, undist_right)
        cv2.imwrite(str(debug_paths["previews"] / f"frame_{frame_index:06d}_undistorted.jpg"), combined)


def quality_advice(
    left_rms: float,
    right_rms: float,
    stereo_rms: float,
    frames_used: int,
    stereo_frames_used: int,
) -> list[str]:
    advice = []
    worst_mono = max(left_rms, right_rms)

    if frames_used < 15:
        advice.append(
            "Frame count is low. For VR180, try for 20-50 accepted pairs with the board covering center, edges, and corners."
        )
    elif frames_used < 30:
        advice.append("Frame count is usable, but more accepted poses usually improves edge behavior for fisheye lenses.")
    else:
        advice.append("Frame count looks healthy.")

    if stereo_frames_used < frames_used:
        advice.append(
            f"Stereo used {stereo_frames_used} of {frames_used} accepted pairs after selecting a constant shared-ID subset for OpenCV."
        )

    if worst_mono < 0.6 and stereo_rms < 0.8:
        advice.append("RMS errors look excellent for a monitor-based ChArUco capture.")
    elif worst_mono < 1.2 and stereo_rms < 1.5:
        advice.append("RMS errors look practical for first-pass VR180 remapping.")
    elif worst_mono < 2.0 and stereo_rms < 2.5:
        advice.append("RMS errors are marginal. Remapping may work, but inspect vertical alignment and edge sharpness carefully.")
    else:
        advice.append("RMS errors are high. Capture more varied poses, improve focus/exposure, and ensure the board is not mirrored or clipped.")

    advice.append(
        "Use the undistortion previews and rejected-frame CSV to check coverage. Good VR180 calibration needs observations near fisheye edges, not only the image center."
    )
    advice.append(
        "T is reported in squareLength units. Re-run with a physical --square-length if you need metric baseline."
    )
    return advice


def build_output_data(
    args: argparse.Namespace,
    input_meta: dict,
    image_size: tuple[int, int],
    accepted: list[AcceptedFrame],
    rejected: list[dict],
    left: dict,
    right: dict,
    stereo: dict,
    object_aspect_metadata: dict,
    stereo_frames: list[AcceptedFrame],
    stereo_ids: np.ndarray,
) -> dict:
    frame_indices = [int(frame.frame_index) for frame in accepted]
    shared_counts = [int(frame.shared_ids.size) for frame in accepted]
    stereo_frame_indices = [int(frame.frame_index) for frame in stereo_frames]

    return {
        "schema": "vr180_fisheye_charuco_calibration_v1",
        "opencv_version": cv2.__version__,
        "created_unix_time": time.time(),
        "input": input_meta,
        "board": {
            "type": "ChArUco",
            "dictionary": DICT_NAME,
            "squares_x": int(args.squares_x),
            "squares_y": int(args.squares_y),
            "square_length": float(args.square_length),
            "marker_length": float(args.marker_length),
            "marker_length_ratio": float(args.marker_length / args.square_length),
            "display_resolution": [int(args.display_width), int(args.display_height)],
            "physical_object_aspect": object_aspect_metadata,
            "object_point_units": "square_length units",
        },
        "sampling": {
            "frame_step": int(args.frame_step),
            "start_frame": int(args.start_frame),
            "max_pairs": int(args.max_pairs),
            "min_shared_corners": int(args.min_corners),
        },
        "image_size": {
            "width": int(image_size[0]),
            "height": int(image_size[1]),
        },
        "frames": {
            "used": len(accepted),
            "rejected": len(rejected),
            "accepted_frame_indices": frame_indices,
            "shared_corner_counts": shared_counts,
            "stereo_used": len(stereo_frames),
            "stereo_frame_indices": stereo_frame_indices,
            "stereo_common_corner_count": int(stereo_ids.size),
            "stereo_common_corner_ids": [int(value) for value in stereo_ids.tolist()],
        },
        "left": {
            "model": "opencv_fisheye",
            "K": matrix_to_list(left["K"]),
            "D": vector_to_list(left["D"]),
            "rms_reprojection_error_px": float(left["rms"]),
            "pinhole_initializer_rms_px": left["pinhole_initializer_rms"],
            "per_frame_rms_px": [float(v) for v in left["per_frame_rms"]],
        },
        "right": {
            "model": "opencv_fisheye",
            "K": matrix_to_list(right["K"]),
            "D": vector_to_list(right["D"]),
            "rms_reprojection_error_px": float(right["rms"]),
            "pinhole_initializer_rms_px": right["pinhole_initializer_rms"],
            "per_frame_rms_px": [float(v) for v in right["per_frame_rms"]],
        },
        "stereo": {
            "rms_reprojection_error_px": float(stereo["rms"]),
            "fixed_intrinsics": bool(stereo["fixed_intrinsics"]),
            "R_left_to_right": matrix_to_list(stereo["R"]),
            "T_left_to_right": vector_to_list(stereo["T"]),
            "translation_norm": float(np.linalg.norm(stereo["T"])),
            "coordinate_convention": "OpenCV fisheye.stereoCalibrate: X_right = R * X_left + T",
        },
        "notes": [
            "K maps camera rays to pixels for the corresponding fisheye image.",
            "D contains OpenCV fisheye distortion coefficients [k1, k2, k3, k4].",
            "R_left_to_right and T_left_to_right describe the transform from the left camera coordinate frame to the right camera coordinate frame.",
            "Translations are in the same units as square_length.",
        ],
    }


def main() -> int:
    args = parse_args()
    debug_dir = args.debug_dir or args.output.with_suffix("").parent / f"{args.output.with_suffix('').name}_debug"
    debug_paths = make_dirs(debug_dir)

    log(f"OpenCV version: {cv2.__version__}")
    log(f"Using ChArUco board {args.squares_x}x{args.squares_y}, dictionary {DICT_NAME}")
    log(f"Debug output folder: {debug_paths['root']}")

    finder = CharucoFinder(args.squares_x, args.squares_y, args.square_length, args.marker_length)
    finder.board_corners, object_aspect_metadata = apply_object_aspect(
        finder.board_corners,
        args.object_aspect,
        args.display_width,
        args.display_height,
        args.squares_x,
        args.squares_y,
    )
    if args.object_aspect == "display":
        log(
            "Using display-aspect object points: "
            f"X pitch is {object_aspect_metadata['x_pitch_per_square_length']:.6f}x Y pitch"
        )
    else:
        log("Using square object points: X and Y pitches are equal")

    max_charuco_corners = (args.squares_x - 1) * (args.squares_y - 1)
    if args.min_corners > max_charuco_corners:
        fail(f"--min-corners={args.min_corners} exceeds board maximum {max_charuco_corners}.")

    accepted, rejected, image_size, preview_frames, input_meta = collect_observations(args, finder, debug_paths)
    write_rejection_report(debug_paths["root"] / "rejected_frames.csv", rejected)

    if len(accepted) < args.min_accepted_frames:
        fail(
            f"Only {len(accepted)} accepted frame pairs, need at least {args.min_accepted_frames}. "
            f"See {debug_paths['root'] / 'rejected_frames.csv'} for rejection reasons."
        )

    stereo_frames, stereo_ids = choose_stereo_subset(accepted, args.min_corners, args.min_accepted_frames)
    if len(stereo_frames) < args.min_accepted_frames or stereo_ids.size < args.min_corners:
        fail(
            "Could not find a stable stereo subset with a constant shared ChArUco ID set. "
            f"Best found {len(stereo_frames)} frames and {stereo_ids.size} common corners; "
            f"need at least {args.min_accepted_frames} frames and {args.min_corners} corners. "
            "Try lowering --min-corners or capture more board poses with the full board visible."
        )
    log(
        f"Stereo will use {len(stereo_frames)} accepted pairs with "
        f"{stereo_ids.size} common ChArUco corner IDs"
    )

    sets = build_calibration_sets(accepted, finder.board_corners, stereo_frames, stereo_ids)
    left = calibrate_one_camera("left", sets["left_obj"], sets["left_img"], image_size, args)
    right = calibrate_one_camera("right", sets["right_obj"], sets["right_img"], image_size, args)
    stereo = stereo_calibrate(sets, image_size, left, right, args)

    write_accepted_report(
        debug_paths["root"] / "accepted_frames.csv",
        accepted,
        left["per_frame_rms"],
        right["per_frame_rms"],
        {int(frame.frame_index) for frame in stereo_frames},
    )

    if args.undistort_previews > 0:
        save_undistortion_previews(preview_frames, image_size, left, right, args, debug_paths)

    data = build_output_data(
        args,
        input_meta,
        image_size,
        accepted,
        rejected,
        left,
        right,
        stereo,
        object_aspect_metadata,
        stereo_frames,
        stereo_ids,
    )
    write_results(args.output, data)

    print()
    log(f"Wrote calibration: {args.output}")
    log(f"Wrote rejected-frame report: {debug_paths['root'] / 'rejected_frames.csv'}")
    log(f"Wrote accepted-frame report: {debug_paths['root'] / 'accepted_frames.csv'}")
    log(f"Wrote drawn detection samples: {debug_paths['detections']}")
    if args.undistort_previews > 0:
        log(f"Wrote undistortion previews: {debug_paths['previews']}")

    print("\nPractical VR180 calibration read:")
    for item in quality_advice(left["rms"], right["rms"], stereo["rms"], len(accepted), len(stereo_frames)):
        print(f"  - {item}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
