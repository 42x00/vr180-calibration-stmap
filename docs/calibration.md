# Calibration Workflow

This workflow estimates both lens intrinsics and stereo extrinsics.

## Terms

`K` is the 3x3 camera matrix:

```text
[ fx  0 cx ]
[  0 fy cy ]
[  0  0  1 ]
```

`D` is the OpenCV fisheye distortion vector:

```text
[ k1, k2, k3, k4 ]
```

`R` and `T` describe the transform from the left camera to the right camera:

```text
X_right = R * X_left + T
```

`T` is in `squareLength` units. If you want metric baseline, set `--square-length` to the physical square size in meters.

## Why ChArUco

ChArUco combines ArUco marker IDs with chessboard-like subpixel corners. This matters for fisheye lenses because the board may be partially visible near the image edge. The script matches detected ChArUco IDs to the board object points, then keeps only stereo frames where enough of the same IDs are visible in both eyes.

## Board Generation

Generate the default board:

```bash
python make_charuco_board.py --output charuco_14x10_1920x1080.png
```

Use `--mode fit` unless you deliberately want rectangular physical cells.

If you stretch the board full-screen non-uniformly, calibrate with:

```bash
python calibrate_vr180.py --input stereo.mp4 --object-aspect display
```

Most people should leave the default:

```bash
--object-aspect square
```

## Recommended Capture

Record one continuous clip while moving the rig.

Good coverage includes:

- board centered
- board near left/right/top/bottom edges
- tilted and rolled views
- near and far board sizes
- no severe motion blur

Avoid using frames where only the center of the board is visible. Fisheye calibration needs edge coverage.

## Run Calibration

Side-by-side input:

```bash
python calibrate_vr180.py --input stereo_fisheye.mp4 --layout sbs --frame-step 10 --output calibration.yaml
```

Separate videos:

```bash
python calibrate_vr180.py --left left.mp4 --right right.mp4 --frame-step 10 --output calibration.yaml
```

Useful options:

```text
--frame-step N              sample every Nth frame
--min-corners N             require at least N shared ChArUco IDs
--debug-dir DIR             output drawn detections and reports
--stereo-refine-intrinsics  let stereo calibration adjust K/D
```

By default, stereo calibration keeps intrinsics fixed after each camera is individually calibrated. That is usually the right choice.

## What Is A Good RMS?

For high-resolution fisheye footage, rough guidance:

```text
< 0.6 px       excellent
0.6-1.2 px     generally practical
1.2-2.0 px     inspect carefully
> 2.0 px       likely bad capture, board mismatch, or wrong model
```

RMS alone is not proof. Always inspect the debug frames and rejected-frame report.

## Why The Script Uses A Pinhole Initializer

`cv2.fisheye.calibrate` is nonlinear. With very wide lenses, a zero-initialized camera matrix can converge to a bad local minimum. The script first runs a regular pinhole calibration only to get a plausible starting `K`, then runs the actual fisheye calibration.

The final result is still OpenCV fisheye `K/D`.
