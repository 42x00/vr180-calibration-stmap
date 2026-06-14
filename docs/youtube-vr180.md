# YouTube VR180 Output Notes

This toolkit produces a stereo side-by-side 180 equirectangular render target. That is the common editing/upload path.

## Render Target

Use a 2:1 frame where each eye is square:

```text
3840x1920 output -> two 1920x1920 eyes
7680x3840 output -> two 3840x3840 eyes
```

The left eye should be on the left. The right eye should be on the right.

## Metadata

YouTube needs VR/spatial metadata. After rendering, inject metadata that describes:

```text
Projection: 180 equirectangular / VR180
Stereo layout: left-right / side-by-side
```

Google's Spatial Media tools are a common reference implementation:

https://github.com/google/spatial-media

YouTube's upload help also notes that 180/360 video usually needs stitching/editing and metadata before upload:

https://support.google.com/youtube/answer/6178631

## Google Mesh VR180 vs Equirectangular VR180

Google's VR180 notes also describe a mesh-projection path where raw fisheye imagery can be preserved with per-eye projection meshes:

https://github.com/google/spatial-media/blob/master/docs/vr180.md

That is different from the STMap workflow. STMaps are most useful when you want a normal remapped stereo equirectangular video for editing and upload.
