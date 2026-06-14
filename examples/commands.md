# Example Commands

## Make A 1920x1080 Board

```bash
python make_charuco_board.py --output charuco_14x10_1920x1080.png
```

## Calibrate Raw SBS Fisheye Video

```bash
python calibrate_vr180.py --input stereo_fisheye.mp4 --layout sbs --frame-step 10 --output calibration.yaml
```

## Fast Probe

```bash
python calibrate_vr180.py --input stereo_fisheye.mp4 --layout sbs --frame-step 30 --max-pairs 30 --output calibration_probe.yaml
```

## Generate A Full-Resolution 7680x3840 STMap

```bash
python generate_vr180_stmap.py --calibration calibration.yaml --output vr180_stmap_sbs_7680x3840.exr
```

## Generate A Flipped-Y STMap

```bash
python generate_vr180_stmap.py --calibration calibration.yaml --output vr180_stmap_sbs_7680x3840_yflipped.exr --stmap-v-origin bottom-left
```

## Generate A 3840x2160 Screen-Capture STMap

Use this when a 2:1 video is displayed at the top of a 16:9 3840x2160 display:

```bash
python generate_vr180_stmap.py ^
  --calibration calibration.yaml ^
  --output vr180_stmap_capture3840x2160_top_to_vr180_3840x1920_yflipped.exr ^
  --source-width 3840 --source-height 2160 ^
  --source-active-x 0 --source-active-y 0 ^
  --source-active-width 3840 --source-active-height 1920 ^
  --output-eye-width 1920 --output-eye-height 1920 ^
  --stmap-v-origin bottom-left
```
