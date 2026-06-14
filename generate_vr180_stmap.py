#!/usr/bin/env python3
"""
Generate an EXR STMap for remapping calibrated stereo fisheye footage to VR180.

Default target layout:
  - Output is side-by-side stereo.
  - Each eye is a square 180 x 180 degree equirectangular image.
  - The full output frame is therefore 2:1, e.g. 7680x3840.

The STMap is an inverse map:
  - For each output pixel, red stores the normalized source X coordinate.
  - Green stores the normalized source Y coordinate.
  - Blue is a constant helper channel.

Use this map in Nuke/Fusion/Natron-style STMap tools to sample the original
side-by-side fisheye frame and produce YouTube-friendly stereo VR180 imagery.

Notes:
  - OpenCV image arrays are BGR, so this script writes B=constant, G=source_y,
    R=source_x. In compositing apps the EXR channels appear as RGB.
  - STMap coordinate conventions vary. The default is top-left origin because
    image pixel coordinates and common Nuke expressions use y increasing down.
    Use --stmap-v-origin bottom-left if your STMap node samples upside down.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np


def log(message: str) -> None:
    print(message, flush=True)


def fail(message: str) -> None:
    raise RuntimeError(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a float32 EXR STMap from calibrated dual-fisheye SBS footage to stereo VR180 equirectangular."
    )
    parser.add_argument("--calibration", type=Path, default=Path("calibration.yaml"), help="Calibration JSON/YAML file.")
    parser.add_argument("--output", type=Path, default=Path("vr180_stmap_sbs.exr"), help="Output STMap EXR path.")
    parser.add_argument("--mask-output", type=Path, default=None, help="Optional validity mask EXR path.")
    parser.add_argument("--preview-video", type=Path, default=None, help="Optional SBS video to preview-remap one frame.")
    parser.add_argument("--preview-output", type=Path, default=Path("vr180_stmap_preview.jpg"), help="Preview image path.")
    parser.add_argument("--preview-frame", type=int, default=0, help="Frame index to use for --preview-video.")

    parser.add_argument("--output-eye-width", type=int, default=0, help="Per-eye output width. Default: calibrated eye width.")
    parser.add_argument("--output-eye-height", type=int, default=0, help="Per-eye output height. Default: calibrated eye height.")
    parser.add_argument("--input-layout", choices=["sbs"], default="sbs", help="Source layout. Currently only side-by-side.")
    parser.add_argument("--source-width", type=int, default=0, help="Width of the actual source canvas sampled by the STMap.")
    parser.add_argument("--source-height", type=int, default=0, help="Height of the actual source canvas sampled by the STMap.")
    parser.add_argument("--source-active-x", type=int, default=0, help="X offset of the active video rectangle inside the source canvas.")
    parser.add_argument("--source-active-y", type=int, default=0, help="Y offset of the active video rectangle inside the source canvas.")
    parser.add_argument("--source-active-width", type=int, default=0, help="Width of the active video rectangle inside the source canvas.")
    parser.add_argument("--source-active-height", type=int, default=0, help="Height of the active video rectangle inside the source canvas.")

    parser.add_argument(
        "--stmap-v-origin",
        choices=["top-left", "bottom-left"],
        default="top-left",
        help="Green-channel convention for source Y coordinates.",
    )
    parser.add_argument("--blue-value", type=float, default=0.0, help="Constant blue channel value.")
    parser.add_argument(
        "--no-rectify",
        action="store_true",
        help="Do not use fisheye stereoRectify rotations. Mainly useful for debugging.",
    )
    parser.add_argument(
        "--no-zero-disparity",
        action="store_true",
        help="Do not ask stereoRectify to align the principal points. Rectification rotations are still used.",
    )
    parser.add_argument("--yaw", type=float, default=0.0, help="Extra output yaw in degrees, positive turns view right.")
    parser.add_argument("--pitch", type=float, default=0.0, help="Extra output pitch in degrees, positive looks up.")
    parser.add_argument("--roll", type=float, default=0.0, help="Extra output roll in degrees, positive clockwise.")
    parser.add_argument("--chunk-rows", type=int, default=96, help="Rows processed per chunk to control memory use.")

    args = parser.parse_args()
    if args.output_eye_width < 0 or args.output_eye_height < 0:
        parser.error("--output-eye-width and --output-eye-height must be non-negative.")
    if args.source_width < 0 or args.source_height < 0:
        parser.error("--source-width and --source-height must be non-negative.")
    if args.source_active_x < 0 or args.source_active_y < 0:
        parser.error("--source-active-x and --source-active-y must be non-negative.")
    if args.source_active_width < 0 or args.source_active_height < 0:
        parser.error("--source-active-width and --source-active-height must be non-negative.")
    if args.preview_frame < 0:
        parser.error("--preview-frame must be non-negative.")
    if args.chunk_rows <= 0:
        parser.error("--chunk-rows must be positive.")
    return args


def read_calibration(path: Path) -> dict:
    if not path.exists():
        fail(f"Calibration file does not exist: {path}")

    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml  # type: ignore

            return yaml.safe_load(text)
        except ModuleNotFoundError as exc:
            raise RuntimeError(f"{path} is not JSON, and PyYAML is not installed to parse YAML.") from exc


def as_k(data: dict, side: str) -> np.ndarray:
    return np.asarray(data[side]["K"], dtype=np.float64).reshape(3, 3)


def as_d(data: dict, side: str) -> np.ndarray:
    return np.asarray(data[side]["D"], dtype=np.float64).reshape(4, 1)


def load_camera_data(data: dict):
    image_size = (int(data["image_size"]["width"]), int(data["image_size"]["height"]))
    K1 = as_k(data, "left")
    D1 = as_d(data, "left")
    K2 = as_k(data, "right")
    D2 = as_d(data, "right")
    R = np.asarray(data["stereo"]["R_left_to_right"], dtype=np.float64).reshape(3, 3)
    T = np.asarray(data["stereo"]["T_left_to_right"], dtype=np.float64).reshape(3, 1)
    return image_size, K1, D1, K2, D2, R, T


def rotation_x(degrees: float) -> np.ndarray:
    radians = math.radians(degrees)
    c, s = math.cos(radians), math.sin(radians)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rotation_y(degrees: float) -> np.ndarray:
    radians = math.radians(degrees)
    c, s = math.cos(radians), math.sin(radians)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rotation_z(degrees: float) -> np.ndarray:
    radians = math.radians(degrees)
    c, s = math.cos(radians), math.sin(radians)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def extra_output_rotation(args: argparse.Namespace) -> np.ndarray:
    # OpenCV camera coordinates: +X right, +Y down, +Z forward.
    # "Pitch up" is negative rotation around X because +Y points downward.
    return rotation_z(args.roll) @ rotation_y(args.yaw) @ rotation_x(-args.pitch)


def rectification_rotations(
    image_size: tuple[int, int],
    K1: np.ndarray,
    D1: np.ndarray,
    K2: np.ndarray,
    D2: np.ndarray,
    R: np.ndarray,
    T: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray]:
    if args.no_rectify:
        return np.eye(3, dtype=np.float64), np.eye(3, dtype=np.float64)

    flags = 0 if args.no_zero_disparity else cv2.fisheye.CALIB_ZERO_DISPARITY
    R1, R2, _, _, _ = cv2.fisheye.stereoRectify(
        K1,
        D1,
        K2,
        D2,
        image_size,
        R,
        T,
        flags,
        balance=0.0,
        fov_scale=1.0,
    )
    return R1.astype(np.float64), R2.astype(np.float64)


def equirect_rays(width: int, y0: int, y1: int, height: int) -> np.ndarray:
    x = (np.arange(width, dtype=np.float32) + 0.5) / float(width)
    y = (np.arange(y0, y1, dtype=np.float32) + 0.5) / float(height)

    lon = (x - 0.5) * np.float32(math.pi)
    lat = (0.5 - y) * np.float32(math.pi)

    sin_lon = np.sin(lon)[None, :]
    cos_lon = np.cos(lon)[None, :]
    sin_lat = np.sin(lat)[:, None]
    cos_lat = np.cos(lat)[:, None]

    rays = np.empty((y1 - y0, width, 3), dtype=np.float32)
    rays[..., 0] = cos_lat * sin_lon
    rays[..., 1] = -sin_lat
    rays[..., 2] = cos_lat * cos_lon
    return rays


def project_eye_chunk(
    rays_rect: np.ndarray,
    rectification_R: np.ndarray,
    output_R: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    # Dest VR180 ray -> optional user output rotation -> original camera ray.
    # OpenCV rectification maps original normalized rays to rectified rays by R,
    # so the inverse map uses R.T.
    rays = rays_rect.reshape(-1, 3).astype(np.float64)
    rays = (output_R @ rays.T).T
    rays_cam = (rectification_R.T @ rays.T).T

    valid_z = rays_cam[:, 2] > 1e-6
    points = rays_cam.reshape(1, -1, 3)
    image_points, _ = cv2.fisheye.projectPoints(
        points,
        np.zeros((3, 1), dtype=np.float64),
        np.zeros((3, 1), dtype=np.float64),
        K,
        D,
    )
    image_points = image_points.reshape(rays_rect.shape[0], rays_rect.shape[1], 2)
    valid_z = valid_z.reshape(rays_rect.shape[0], rays_rect.shape[1])
    return image_points.astype(np.float32), valid_z


def generate_stmap(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, dict]:
    data = read_calibration(args.calibration)
    image_size, K1, D1, K2, D2, R, T = load_camera_data(data)
    eye_w, eye_h = image_size
    out_eye_w = args.output_eye_width or eye_w
    out_eye_h = args.output_eye_height or eye_h
    out_w = out_eye_w * 2
    out_h = out_eye_h

    if args.input_layout != "sbs":
        fail("Only side-by-side input is currently supported.")

    calibrated_input_w = eye_w * 2
    calibrated_input_h = eye_h
    input_w = args.source_width or calibrated_input_w
    input_h = args.source_height or calibrated_input_h
    active_x = args.source_active_x
    active_y = args.source_active_y
    active_w = args.source_active_width or input_w
    active_h = args.source_active_height or input_h

    if active_x + active_w > input_w or active_y + active_h > input_h:
        fail(
            "The active source rectangle must fit inside the source canvas: "
            f"canvas={input_w}x{input_h}, active=({active_x},{active_y},{active_w},{active_h})"
        )

    scale_x = active_w / float(calibrated_input_w)
    scale_y = active_h / float(calibrated_input_h)
    R1, R2 = rectification_rotations(image_size, K1, D1, K2, D2, R, T, args)
    R_extra = extra_output_rotation(args)

    stmap = np.empty((out_h, out_w, 3), dtype=np.float32)
    stmap[..., 0] = np.float32(args.blue_value)
    stmap[..., 1] = 0.0
    stmap[..., 2] = 0.0
    mask = np.zeros((out_h, out_w), dtype=np.float32)

    eyes = [
        ("left", 0, K1, D1, R1, 0),
        ("right", out_eye_w, K2, D2, R2, eye_w),
    ]

    for eye_name, out_x0, K, D, rect_R, source_x_offset in eyes:
        log(f"Projecting {eye_name} eye...")
        for y0 in range(0, out_h, args.chunk_rows):
            y1 = min(out_h, y0 + args.chunk_rows)
            rays = equirect_rays(out_eye_w, y0, y1, out_h)
            src_xy, valid_z = project_eye_chunk(rays, rect_R, R_extra, K, D)
            src_x_raw = src_xy[..., 0] + float(source_x_offset)
            src_y_raw = src_xy[..., 1]
            src_x = active_x + src_x_raw * scale_x
            src_y = active_y + src_y_raw * scale_y

            valid = (
                valid_z
                & (src_x_raw >= 0.0)
                & (src_x_raw <= calibrated_input_w - 1)
                & (src_y_raw >= 0.0)
                & (src_y_raw <= calibrated_input_h - 1)
                & (src_x >= 0.0)
                & (src_x <= input_w - 1)
                & (src_y >= 0.0)
                & (src_y <= input_h - 1)
            )

            u = src_x / float(input_w - 1)
            v = src_y / float(input_h - 1)
            if args.stmap_v_origin == "bottom-left":
                v = 1.0 - v

            x1 = out_x0 + out_eye_w
            stmap[y0:y1, out_x0:x1, 2] = np.where(valid, u, 0.0)
            stmap[y0:y1, out_x0:x1, 1] = np.where(valid, v, 0.0)
            mask[y0:y1, out_x0:x1] = valid.astype(np.float32)

    metadata = {
        "input_size": [input_w, input_h],
        "calibrated_input_size": [calibrated_input_w, calibrated_input_h],
        "source_active_rect": [active_x, active_y, active_w, active_h],
        "input_eye_size": [eye_w, eye_h],
        "output_size": [out_w, out_h],
        "output_eye_size": [out_eye_w, out_eye_h],
        "stmap_v_origin": args.stmap_v_origin,
        "rectified": not args.no_rectify,
        "zero_disparity": not args.no_zero_disparity,
        "yaw_pitch_roll_degrees": [args.yaw, args.pitch, args.roll],
        "valid_fraction": float(mask.mean()),
    }
    return stmap, mask, metadata


def write_exr(path: Path, image: np.ndarray) -> None:
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    path.parent.mkdir(parents=True, exist_ok=True)
    params = [
        cv2.IMWRITE_EXR_TYPE,
        cv2.IMWRITE_EXR_TYPE_FLOAT,
        cv2.IMWRITE_EXR_COMPRESSION,
        cv2.IMWRITE_EXR_COMPRESSION_ZIP,
    ]
    ok = cv2.imwrite(str(path), image, params)
    if not ok:
        fail(f"OpenCV failed to write EXR: {path}")


def save_preview(args: argparse.Namespace, stmap: np.ndarray, metadata: dict) -> None:
    if args.preview_video is None:
        return
    if not args.preview_video.exists():
        fail(f"Preview video does not exist: {args.preview_video}")

    cap = cv2.VideoCapture(str(args.preview_video))
    if not cap.isOpened():
        fail(f"Could not open preview video: {args.preview_video}")
    try:
        if args.preview_frame:
            cap.set(cv2.CAP_PROP_POS_FRAMES, args.preview_frame)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        fail(f"Could not read preview frame {args.preview_frame} from {args.preview_video}")

    input_w, input_h = metadata["input_size"]
    calibrated_w, calibrated_h = metadata["calibrated_input_size"]
    active_x, active_y, active_w, active_h = metadata["source_active_rect"]

    frame_h, frame_w = frame.shape[:2]
    if (frame_w, frame_h) != (input_w, input_h):
        if (frame_w, frame_h) == (calibrated_w, calibrated_h):
            canvas = np.zeros((input_h, input_w, frame.shape[2]), dtype=frame.dtype)
            resized = cv2.resize(frame, (active_w, active_h), interpolation=cv2.INTER_AREA)
            canvas[active_y : active_y + active_h, active_x : active_x + active_w] = resized
            frame = canvas
        else:
            fail(
                "Preview frame size does not match the STMap source canvas or calibrated input: "
                f"frame={frame_w}x{frame_h}, source={input_w}x{input_h}, calibrated={calibrated_w}x{calibrated_h}"
            )

    map_x = stmap[..., 2] * float(input_w - 1)
    map_y_norm = stmap[..., 1]
    if args.stmap_v_origin == "bottom-left":
        map_y_norm = 1.0 - map_y_norm
    map_y = map_y_norm * float(input_h - 1)

    preview = cv2.remap(
        frame,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    args.preview_output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.preview_output), preview):
        fail(f"Could not write preview image: {args.preview_output}")


def main() -> int:
    args = parse_args()
    log(f"Reading calibration: {args.calibration}")
    stmap, mask, metadata = generate_stmap(args)

    log(f"Writing STMap EXR: {args.output}")
    write_exr(args.output, stmap)

    mask_output = args.mask_output
    if mask_output is None:
        mask_output = args.output.with_name(f"{args.output.stem}_mask.exr")
    log(f"Writing validity mask EXR: {mask_output}")
    write_exr(mask_output, mask)

    metadata_output = args.output.with_suffix(".json")
    metadata_output.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    log(f"Writing metadata sidecar: {metadata_output}")

    save_preview(args, stmap, metadata)
    if args.preview_video is not None:
        log(f"Writing preview: {args.preview_output}")

    log(f"Done. Valid STMap coverage: {metadata['valid_fraction'] * 100.0:.2f}%")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
