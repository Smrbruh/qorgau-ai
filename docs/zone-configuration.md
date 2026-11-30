# Zone configuration

Zones are operator-configured polygons that define where stopping is *policy-relevant*.
They are **not** automatic yellow-line recognition and carry no legal meaning.

## 1. File format

```yaml
schema_version: 1
sources:
  - source_id: "data/raw/clip.mp4"   # must equal the P1 source_id (path as passed to the CLI)
    resolution: [640, 480]
    calibration: null                 # optional, see calibration-guide.md
    zones:
      - id: demo_right_lane
        name: "Illustrative no-stopping zone"
        type: NO_STOPPING             # NO_STOPPING | NO_PARKING | MONITOR_ONLY
        version: "1"
        points: [[300, 360], [560, 360], [600, 465], [270, 465]]
        hysteresis_px: 4              # spatial Schmitt trigger
        flow_direction: [1, 0]        # optional; used for queue headway
```

Validation rules (all hard errors):

* `schema_version` must be `1`;
* source ids unique; zone ids unique per source;
* at least 3 finite vertices per zone, non-zero area, no self-intersection;
* points inside the configured resolution;
* `flow_direction` non-zero when present;
* calibration valid (see calibration guide).

## 2. Zone types

| Type | Behaviour |
| --- | --- |
| `NO_STOPPING` | potential events; queue-suspected vehicles exempt by default |
| `NO_PARKING` | same mechanism; typically a longer `min_stationary_duration_s` |
| `MONITOR_ONLY` | observations and state tracking only, **never** an event |

Types are policy categories, not verified legal restrictions. Do not describe a
`NO_STOPPING` zone as a legally confirmed yellow line.

## 3. Resolution and source binding

`source_id` must match the value P1 writes into observations (the path as passed to
`run`, or the camera/stream label). Zones without a matching source are ignored at
runtime. A configured resolution that differs from the frame is a hard error, because
silently rescaling coordinates would move the zone.

## 4. Choosing coordinates

1. Draw the zone on a still frame (`artifacts/demo/annotated_zone_frame.jpg` style).
2. Keep the polygon inside the road surface; do not include sidewalks or sky.
3. Use `hysteresis_px` roughly equal to the expected box jitter (2–8 px at 640×480,
   8–16 px at 1080p).
4. Prefer several small zones over one huge zone: a huge zone contains more legitimate
   stopping (bus stops, lights, queues).
5. Set `flow_direction` along the lane axis so queue headway is measured
   longitudinally rather than as a raw Euclidean distance.

## 5. Validation

```bash
python -m qorgau validate-zones --zones configs/zones.example.yaml
python -m qorgau validate-zones --zones configs/zones.example.yaml --json
```

## 6. Policy per zone

Thresholds can be overridden per zone in the policy file:

```yaml
zone_overrides:
  yellow_line_stop:
    min_stationary_duration_s: 10.0
    queue_exempt_no_stopping: false
```

Unknown override keys are rejected. Overrides never change units: metric thresholds
apply only in calibrated mode.

## 7. Demonstration configuration is not deployment configuration

`configs/zones.example.yaml` and `configs/demo_policy.yaml` are illustrative. They are
drawn on a Swedish motorway clip for integration testing, not on a Zhezkazgan
yellow-line camera. Replace them with authorized, measured geometry before any pilot.
