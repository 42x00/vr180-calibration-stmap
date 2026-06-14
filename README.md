# VR180 Calibration and STMap Toolkit

Tools and notes for people who turn dual-fisheye or modified 360 cameras into stereo VR180 cameras.

This repo solves the practical missing steps:

- generate a monitor-friendly ChArUco calibration board
- calibrate left/right fisheye intrinsics
- calibrate stereo extrinsics between the two lenses
- validate whether the calibration is believable
- generate float EXR STMaps that remap dual fisheye footage to stereo VR180 equirectangular
- handle common source-layout problems, including screen captures with black bars

The default workflow targets a side-by-side dual-fisheye source and creates a side-by-side stereo 180 equirectangular output that can be rendered and tagged for YouTube VR180.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

On macOS/Linux, activate with:

```bash
source .venv/bin/activate
```

## 1. Make The ChArUco Board

```bash
python make_charuco_board.py --output charuco_14x10_1920x1080.png
```

Display it full-screen on a monitor. The default preserves true square cells and adds margins if the screen aspect ratio does not match the board. Do not non-uniformly stretch the board unless you also pass `--object-aspect display` during calibration.

Default board:

- 14 x 10 squares
- `DICT_6X6_250`
- marker ratio `0.7`
- true square cells

## 2. Record Calibration Video

Record a moving calibration pass with both fisheye lenses seeing the monitor.

Good capture habits:

- include the board near the center and near the fisheye edges
- rotate and tilt the camera, not only pan left/right
- avoid motion blur and blown-out white squares
- keep the monitor plane flat and still
- capture at least 20-50 useful stereo pairs

## 3. Calibrate

For a side-by-side stereo video:

```bash
python calibrate_vr180.py --input stereo_fisheye.mp4 --layout sbs --frame-step 10 --output calibration.yaml
```

For separate left/right videos:

```bash
python calibrate_vr180.py --left left.mp4 --right right.mp4 --frame-step 10 --output calibration.yaml
```

The calibration output includes:

- left `K`, `D`
- right `K`, `D`
- image size
- stereo `R`, `T`
- RMS reprojection errors
- accepted/rejected frame reports
- drawn ChArUco debug frames
- optional undistortion previews

See [docs/calibration.md](docs/calibration.md) for details.

## 4. Generate A VR180 STMap

For raw side-by-side fisheye input where the source frame is still the calibrated frame size:

```bash
python generate_vr180_stmap.py --calibration calibration.yaml --output vr180_stmap.exr
```

If your compositor flips the Y coordinate, regenerate with:

```bash
python generate_vr180_stmap.py --calibration calibration.yaml --output vr180_stmap_yflipped.exr --stmap-v-origin bottom-left
```

For a 3840x2160 screen capture where the actual 2:1 video is shown at the top as 3840x1920 with a 240 px black bar at the bottom:

```bash
python generate_vr180_stmap.py ^
  --calibration calibration.yaml ^
  --output vr180_stmap_capture3840x2160_top_to_vr180_3840x1920.exr ^
  --source-width 3840 --source-height 2160 ^
  --source-active-x 0 --source-active-y 0 ^
  --source-active-width 3840 --source-active-height 1920 ^
  --output-eye-width 1920 --output-eye-height 1920 ^
  --stmap-v-origin bottom-left
```

See [docs/stmap.md](docs/stmap.md) for the math and channel conventions.

## 5. Render And Tag For YouTube

The generated STMap converts the source to stereo side-by-side 180 equirectangular. After rendering the remapped video, inject VR/VR180 metadata before upload.

See [docs/youtube-vr180.md](docs/youtube-vr180.md).

## What The Scripts Assume

- Source camera model is OpenCV fisheye.
- The two lenses are side-by-side.
- Stereo transform follows OpenCV convention: `X_right = R * X_left + T`.
- VR180 output is the front 180 x 180 degree hemisphere per eye.
- Extra lens FOV beyond 180 degrees is treated as overscan, not squeezed into the final 180 view.

## References

- OpenCV fisheye model and stereo calibration: https://docs.opencv.org/4.x/db/d58/group__calib3d__fisheye.html
- OpenCV camera calibration concepts: https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html
- Google Spatial Media VR180 notes: https://github.com/google/spatial-media/blob/master/docs/vr180.md
- YouTube VR upload help: https://support.google.com/youtube/answer/6178631
