#!/usr/bin/env python3
"""
Generate a monitor-friendly ChArUco calibration board image.

The default board matches the calibration scripts:
  - 14 x 10 squares
  - DICT_6X6_250
  - marker length ratio 0.7
  - 1920 x 1080 output canvas

By default this script preserves true square cells and centers the board on the
canvas. Do not stretch the board non-uniformly unless you also calibrate with
--object-aspect display.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a ChArUco board image for monitor-based camera calibration.")
    parser.add_argument("--output", type=Path, default=Path("charuco_14x10_1920x1080.png"))
    parser.add_argument("--width", type=int, default=1920, help="Output canvas width in pixels.")
    parser.add_argument("--height", type=int, default=1080, help="Output canvas height in pixels.")
    parser.add_argument("--squares-x", type=int, default=14, help="Number of board squares along X.")
    parser.add_argument("--squares-y", type=int, default=10, help="Number of board squares along Y.")
    parser.add_argument("--marker-ratio", type=float, default=0.7, help="Marker side length divided by square side length.")
    parser.add_argument(
        "--mode",
        choices=["fit", "stretch"],
        default="fit",
        help="fit preserves square cells with margins; stretch fills the canvas with rectangular cells.",
    )
    parser.add_argument("--margin", type=int, default=20, help="Outer canvas margin for fit mode.")
    args = parser.parse_args()

    if args.width <= 0 or args.height <= 0:
        parser.error("--width and --height must be positive.")
    if args.squares_x < 2 or args.squares_y < 2:
        parser.error("--squares-x and --squares-y must be at least 2.")
    if not (0.0 < args.marker_ratio < 1.0):
        parser.error("--marker-ratio must be in (0, 1).")
    if args.margin < 0:
        parser.error("--margin must be non-negative.")
    return args


def make_board(squares_x: int, squares_y: int, marker_ratio: float):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    if hasattr(cv2.aruco, "CharucoBoard"):
        return cv2.aruco.CharucoBoard((squares_x, squares_y), 1.0, marker_ratio, dictionary)
    return cv2.aruco.CharucoBoard_create(squares_x, squares_y, 1.0, marker_ratio, dictionary)


def main() -> int:
    args = parse_args()
    board = make_board(args.squares_x, args.squares_y, args.marker_ratio)
    canvas = np.full((args.height, args.width), 255, dtype=np.uint8)

    if args.mode == "stretch":
        board_image = board.generateImage((args.width, args.height), marginSize=0)
        canvas[:, :] = board_image
    else:
        max_w = args.width - 2 * args.margin
        max_h = args.height - 2 * args.margin
        if max_w <= 0 or max_h <= 0:
            raise RuntimeError("Margin leaves no drawable area.")

        cell_px = min(max_w // args.squares_x, max_h // args.squares_y)
        if cell_px <= 0:
            raise RuntimeError("Canvas is too small for this board.")

        board_w = int(cell_px * args.squares_x)
        board_h = int(cell_px * args.squares_y)
        board_image = board.generateImage((board_w, board_h), marginSize=0)
        x0 = (args.width - board_w) // 2
        y0 = (args.height - board_h) // 2
        canvas[y0 : y0 + board_h, x0 : x0 + board_w] = board_image

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), canvas):
        raise RuntimeError(f"Failed to write {args.output}")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
