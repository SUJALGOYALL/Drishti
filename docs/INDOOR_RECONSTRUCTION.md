# Indoor 3D reconstruction

The first living-room preview projected seven LiDAR snapshots and kept every third pixel along both image axes. The replay combined each snapshot in the ARKit world frame, then kept one point per 3 cm cell. The resulting PLY was a sparse sample of observed surfaces. The 120 monocular replay records contained estimated object points in different camera frames and could not be combined directly into a room.

## Reproduce

Use the original local forward clip, its ARKitScenes sensor archives, and the corresponding sparse spatial replay. The optional reconstruction dependency includes the viewer library.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-reconstruction.txt
.\.venv\Scripts\python.exe -m prototype.indoor_reconstruction --clip clips/indoor-forward/03-living-room-to-doorway.mp4 --reference tmp/spatial-reference --sparse-run runs/spatial-expanded/living-room --start-at 5 --output runs/indoor-reconstruction/living-room
.\.venv\Scripts\python.exe -m prototype.reconstruction_view --run runs/indoor-reconstruction/living-room
```

The reconstruction integrates high-confidence LiDAR depth using Open3D's truncated signed distance field (TSDF). The world-space voxel width is 2.5 cm and the truncation band extends 7.5 cm from the surface. These values control the fusion grid, with accuracy measured separately. RGB from the local replay provides vertex color. The input clip checksum and existing RGB alignment anchors establish the clip-to-sensor clock. Each depth sample has its own calibrated intrinsics and a camera pose interpolated in position and rotation between registered ARKit poses. Pose gaps above 180 ms and depth timestamps more than 25 ms from the video frame are skipped. [ARKitScenes raw data](https://github.com/apple/ARKitScenes/tree/main/raw) · [Open3D scene integration](https://open3d.org/docs/release/tutorial/reconstruction_system/integrate_scene.html)

Both meshes use the same calibration and TSDF grid. The sparse comparison integrates the original matched times within the selected mapping interval. The dense run attempts a sample every third video frame at 24 fps and projects each depth observation into up to four nearby training views. It keeps an observation if at least one neighboring depth map agrees within 4.5 cm plus 2% of optical depth. The final dense extraction also requires a higher accumulated voxel weight (4.5 versus 0.5 in the seven-frame baseline). A snapshot near each half-second of an integer second is withheld from both meshes. The evaluator casts a subset of rays into each mesh and compares optical depth with the held-out LiDAR value. It reports hit rate, median and 90th percentile absolute depth error on hits, and the rate within 10 cm across all valid held-out rays, counting misses in the denominator. This checks agreement on this sequence, with a same-sensor reference. A matching FARO scan, if available, would provide an independent geometry benchmark.

## Living-room results

At 4.50 s the recorded pose moved 2.93 m by the next 0.125 s sample. RGB-D feature tracking estimated about 1.4 cm of motion over the same interval and reported a median reprojection error of 0.14 px. For this replay, the mesh starts at 5 s and the raw poses and diagnostics cover the full clip. Across 24 frames withheld from integration in the 5–30 s interval, 93.5% of valid LiDAR rays agreed with the 174-frame mesh within 10 cm, versus 79.3% for the six-frame reference mesh. The median absolute depth error on mesh hits was 1.1 cm for the dense mesh. These are same-clip development results, and the mapping interval and fusion settings were selected while inspecting this clip. The mesh represents surfaces from available viewpoints.

## Outputs

| File | Content |
| --- | --- |
| `mesh-dense.ply` and `mesh-sparse.ply` | Colored triangle surfaces in world XYZ, meters, +Z up. |
| `view-reconstruction.html` | Offline interactive mesh comparison with the recorded camera trajectory. |
| `frames.jsonl` | Video and sensor times, frame disposition, applied intrinsics, camera-to-world transforms, valid pixels and corroborating views. |
| `camera-trajectory.jsonl` | Original ARKit pose rows transformed to camera-to-world matrices, timestamped relative to the clip. |
| `camera-motion-checks.jsonl` | Relative camera motion estimated from tracked RGB features with LiDAR depth. Includes accepted inliers, image reprojection error, translation disagreement in meters, and rotation disagreement in degrees against ARKit. |
| `static-planes.json` | Candidate surface planes fitted to the dense mesh, their observed bounds and nearby held-out support. Plane equations are in world coordinates. Walls and floors require semantic verification. |
| `static-object-checks.json` | Reobserved object IDs and shifts in visible surface centers, which vary with occlusion and viewpoint. |
| `summary.json` | Fusion settings, measurements on frames withheld from fusion, and relative camera pose checks. |

A camera-to-world matrix maps optical XYZ (+X right, +Y down, +Z forward) to world XYZ in meters. Its translation is the camera lens position. The relative motion check expresses camera displacement in the starting frame's optical axes. It tracks features in both directions and fits rotation and translation with robust Perspective-n-Point. It verifies the fit against LiDAR depth in the second frame before using it in the motion error summary. Static structure such as door frames and sofa seams can contribute where textured and visible. Treat a couch mask's center as a view-dependent observation. For stronger object anchoring, track specific physical features or align overlapping segmented surfaces before comparing measurements. [OpenCV pose computation](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html)

## Techniques for ordinary video

- **COLMAP** is an offline RGB-only baseline using feature matches, triangulated landmarks, and bundle adjustment. Its camera poses can feed multi-view stereo for denser surfaces. Track registration coverage, translation and rotation error, and scale separately. Use calibrated stereo, synchronized inertial measurements with an appropriate estimator, or surveyed distances for metric scale. Capture translation and overlap for triangulation. [COLMAP tutorial](https://colmap.github.io/tutorial) · [Trajectory metrics](https://github.com/MichaelGrupp/evo/wiki/Metrics)
- **Depth Anything 3** produces multi-view depth and camera poses. Run a small multi-view checkpoint with and without known poses to isolate pose and depth errors. Evaluate metric depth independently if using the metric checkpoint or applying scale calibration. These model estimates require their own held-out tests. [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)
- **ORB-SLAM3** provides a camera-tracking baseline for a live RGB-D, stereo, or calibrated visual-inertial rig. It can reuse landmarks when the wearer revisits an area. Measure pose error, tracking coverage, relocalization time and end-to-end latency on the intended camera before using the trajectory in narration. [ORB-SLAM3 paper](https://arxiv.org/abs/2007.11898)

Pass the resulting world-frame geometry, time-stamped camera pose, per-instance observations, and measurement uncertainty to narration. Unobserved space and vehicle or pedestrian motion require separate evidence before they can support navigation guidance.
