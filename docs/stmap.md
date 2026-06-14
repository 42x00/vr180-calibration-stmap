# STMap Generation

An STMap is an inverse lookup texture. For each output pixel, it stores where to sample from the source image.

This toolkit writes float EXR maps:

```text
R = normalized source X
G = normalized source Y
B = constant helper channel
```

OpenCV stores images internally as BGR, but the EXR channels appear as RGB in compositing software.

## Output Projection

The default output is stereo side-by-side VR180 equirectangular:

```text
left eye  = 180 degrees horizontal x 180 degrees vertical
right eye = 180 degrees horizontal x 180 degrees vertical
```

For a 7680x3840 output:

```text
left eye  = 3840x3840
right eye = 3840x3840
```

For a 3840x1920 output:

```text
left eye  = 1920x1920
right eye = 1920x1920
```

## Mapping Math

For every output pixel:

```text
VR180 equirectangular pixel
-> longitude/latitude inside +/-90 degrees
-> 3D ray in rectified camera space
-> inverse stereo rectification rotation
-> original fisheye camera ray
-> cv2.fisheye.projectPoints(K, D)
-> source image coordinate
-> normalized STMap R/G
```

The fisheye distortion parameters are used in the projection step. If the physical lens sees more than 180 degrees, the extra coverage becomes overscan. The output is still the front 180-degree hemisphere.

## Raw Side-By-Side Source

```bash
python generate_vr180_stmap.py --calibration calibration.yaml --output vr180_stmap.exr
```

If your STMap node samples upside down:

```bash
python generate_vr180_stmap.py --calibration calibration.yaml --output vr180_stmap_yflipped.exr --stmap-v-origin bottom-left
```

## Screen Capture With A Black Bar

If a 2:1 video is shown at the top of a 16:9 3840x2160 display, the active video area is usually:

```text
canvas: 3840x2160
active: x=0, y=0, w=3840, h=1920
black bar: bottom 240 px
```

Generate a map for that source:

```bash
python generate_vr180_stmap.py ^
  --calibration calibration.yaml ^
  --output vr180_stmap_capture3840x2160.exr ^
  --source-width 3840 --source-height 2160 ^
  --source-active-x 0 --source-active-y 0 ^
  --source-active-width 3840 --source-active-height 1920 ^
  --output-eye-width 1920 --output-eye-height 1920 ^
  --stmap-v-origin bottom-left
```

## Coordinate Origin

Different compositors disagree about STMap vertical origin.

Use:

```text
--stmap-v-origin top-left
```

when green `0` means top of the source image.

Use:

```text
--stmap-v-origin bottom-left
```

when green `0` means bottom of the source image.

If your remap is upside down, regenerate with the other option.
