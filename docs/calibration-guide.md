# Calibration guide

Calibration is **optional**. Without it the engine runs in uncalibrated mode and
reports pixel/second proxies. With it, distances and speeds are reported in metres.

## 1. What you need

Four or more point correspondences between image pixels and a real-world plane
(the road surface):

| Correspondence | Image `(u, v)` | World `(X, Y)` metres |
| --- | --- | --- |
| 1 | left near corner of the painted area | (0, 0) |
| 2 | right near corner | (width, 0) |
| 3 | right far corner | (width, depth) |
| 4 | left far corner | (0, depth) |

Measure the real distances with a tape or the road-marking plan. Do **not** guess
them from the video: the whole value of calibration disappears if the world points
are invented.

## 2. Configuration

```yaml
sources:
  - source_id: "data/raw/your_clip.mp4"
    resolution: [1920, 1080]
    calibration:
      id: "zhezkazgan_cam01_plane"
      version: "1"
      image_points: [[420, 880], [1500, 880], [1600, 520], [320, 520]]
      world_points: [[0, 0], [24, 0], [24, 18], [0, 18]]
      valid_region: [[300, 900], [1700, 900], [1700, 500], [300, 500]]
```

* `image_points` and `world_points` must have equal length and at least 4 entries.
* `valid_region` is optional; outside it, points are flagged unreliable.
* Resolution must match the video; a mismatch is a hard error, not a silent guess.

## 3. Quality checks

```bash
python -m qorgau validate-zones --zones configs/your_zones.yaml
```

Reports fitting RMSE, held-out RMSE (when ≥5 points), reliability and the computed
homography fingerprint.

Read the numbers honestly:

* **Four points** → fitting RMSE ~0 by construction; there is no independent check.
  Reliability is capped at 0.6, and the threat model records this.
* **Five or more points** → leave-one-out error is reported. A large held-out error
  means the correspondences are inconsistent or the ground is not planar.
* **Collinear or duplicated points** → rejected at load time.
* **Points at/above the horizon** → rejected at projection time.

## 4. Practical advice

1. Use points spread across the region of interest; avoid all points on one line.
2. Prefer the road plane near the zones that matter (perspective error grows with
   distance).
3. Re-calibrate if the camera is moved, re-focused or bumped. Calibration is bound
   to a source **and** resolution.
4. A calibrated homography does not measure vehicle height, so the bottom-centre
   ground-contact approximation still has error for long vehicles on slopes.
5. Validate with a known length: mark two points a measured distance apart, project
   them, compare. That is a stronger test than any fitting residual.

## 5. Failure modes you will see

| Symptom | Likely cause |
| --- | --- |
| `maps to infinity` error | point at/above the horizon line |
| huge held-out error | wrong world distances, non-planar ground, or wrong pixel picks |
| speeds implausibly high/low | world points in wrong units (cm vs m) |
| `resolution mismatch` | calibration made for a different frame size |
