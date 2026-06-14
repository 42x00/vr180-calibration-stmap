# Validation Checklist

Calibration is not proven by one RMS number. Use several checks.

## 1. Reprojection Error

The calibration script reports left, right, and stereo RMS reprojection errors.

Rough guidance:

```text
< 0.6 px       excellent
0.6-1.2 px     practical
1.2-2.0 px     inspect carefully
> 2.0 px       likely bad
```

Look at:

```text
calibration_debug/accepted_frames.csv
calibration_debug/rejected_frames.csv
calibration_debug/detections/
```

Outlier frames are normal. A pattern of high errors near one edge usually means poor coverage, blur, or a mismatched board model.

## 2. Holdout Validation

Calibrate on alternating frames:

```bash
python calibrate_vr180.py --input stereo.mp4 --frame-step 20 --start-frame 0 --output calibration_a.yaml
python calibrate_vr180.py --input stereo.mp4 --frame-step 20 --start-frame 10 --output calibration_b.yaml
```

Compare `K`, `D`, `R`, and `T`. They should be close enough that remapped footage looks the same.

## 3. Stereo Comfort

After STMap remapping:

- distant points should have little vertical disparity
- horizontal parallax should not feel inverted
- the horizon should not tilt differently between eyes
- straight vertical objects should not split vertically

The best final test is headset viewing. If it causes eye strain, check vertical alignment before blaming encoding or metadata.

## 4. Edge Coverage

For fisheye lenses, edge behavior matters most. A dataset with a low RMS but no edge observations may still produce ugly VR180 remaps.

Capture the board near:

- left edge
- right edge
- top edge
- bottom edge
- corners of the fisheye circle
