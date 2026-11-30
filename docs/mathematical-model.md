# Mathematical model (implemented)

This document describes the mathematics actually implemented in
`src/qorgau/intelligence/`. Anything not implemented is labelled future work.

## 1. Geometry

### 1.1 Polygon area (shoelace)

For vertices `p_0..p_{n-1}`:

```
A = ½ · |Σ_{i=0}^{n-1} (x_i·y_{i+1} − x_{i+1}·y_i)|,  indices mod n
```

### 1.2 Membership

Even-odd ray casting along `+x`; boundary points count as inside (distance to the
edge < 1e-9). For a point `p`, signed distance:

```
s(p) = +dist(p, ∂P)   if p ∈ P
       −dist(p, ∂P)   otherwise
```

Entry requires `s(p) ≥ 0`; exit requires `s(p) ≤ −h` where `h = hysteresis_px`.
This is a Schmitt trigger in space.

### 1.3 Ground contact

For a detection box `(x1, y1, x2, y2)`:

```
g = ((x1 + x2)/2, y2)
```

## 2. Homography (calibration)

### 2.1 Model

```
s·[X, Y, 1]ᵀ = H · [u, v, 1]ᵀ
X = (h11·u + h12·v + h13) / (h31·u + h32·v + h33)
Y = (h21·u + h22·v + h23) / (h31·u + h32·v + h33)
```

`H` maps image pixels `(u, v)` to road-plane metres `(X, Y)`.

### 2.2 Estimation (normalised DLT)

For each correspondence, two rows of `A·h = 0`:

```
[u, v, 1, 0, 0, 0, −X·u, −X·v, −X]
[0, 0, 0, u, v, 1, −Y·u, −Y·v, −Y]
```

Coordinates are normalised by translation to the centroid and scaling to mean
distance `√2` (Hartley normalisation), then `h` is the right singular vector of the
smallest singular value of `A`. Degeneracy: the design matrix must have rank 8
(`σ₇/σ₀ < 1e-9` ⇒ reject). Denominator `|h31·u + h32·v + h33| < 1e-9` ⇒ the point
maps to infinity (at/above the horizon) and is rejected.

### 2.3 Residuals

```
RMSE_fit = sqrt( (1/n) · Σ ||H(p_i) − P_i||² )
```

With `n ≥ 5`, leave-one-out gives an independent estimate:

```
RMSE_LOO = sqrt( (1/n) · Σ ||H_{−i}(p_i) − P_i||² )
```

A four-point fit always has ~zero fitting residual and **no** held-out check; the
`reliability` score is therefore capped at 0.6 when `held_out_rmse_m is None`.
Reliability is a heuristic, not a covariance-derived uncertainty.

## 3. Motion features

Window `W = {(t_k, p_k)}` with `t_k` strictly increasing, bounded by
`window_s` and `max_samples`.

Per-step speed (invalid `Δt ≤ 0` dropped):

```
v_k = ||p_k − p_{k−1}|| / (t_k − t_{k−1})
```

Robust features:

```
net_speed            = ||p_last − p_first|| / (t_last − t_first)
half_drift_speed     = || median(p ∈ first half) − median(p ∈ second half) || /
                       (median(t ∈ second half) − median(t ∈ first half))
recent_speed         = ||p_last − p(t_last − 0.3 s)|| / Δt
displacement_median  = max_k ||p_k − median(p)||
displacement_first   = ||p_last − p_first||
speed_mad            = median_k |v_k − median(v)|
coverage             = min(1, (t_last − t_first) / window_s)
```

`half_drift_speed` is the primary motion signal: symmetric detection jitter cancels
in the medians, while a creeping vehicle still changes the median. `net_speed` is the
fallback when the window has too few samples for a split.

## 4. Stationarity state machine

Let `v = half_drift_speed` (primary), `v_e` enter speed, `v_x` exit speed
(`v_e < v_x`), `d_e` displacement threshold, `W` window length.

Window readiness:

```
ready ⇔ |W| ≥ min_samples  and  span(W) ≥ 0.8·window_s
```

Transitions per observation:

```
MOVING               if v ≥ v_x
STATIONARY_CANDIDATE if ready ∧ v ≤ v_e   (from UNKNOWN/MOVING)
STATIONARY           if candidate age ≥ candidate_after_s
otherwise            keep state (hysteresis deadband)
```

With temporal hysteresis disabled (ablation), `v_x = v_e` and `candidate_after = 0`.

### 4.1 Duration accounting

For consecutive observed samples at `t_{k−1}, t_k`:

```
observed   += (t_k − t_{k−1})   if both samples are stationary-consistent
unobserved += (t_k − t_{k−1})   if the gap exceeds max_observation_gap_s
elapsed     = t_last − t_episode_start
coverage    = observed / elapsed
```

A gap longer than `max_observation_gap_s` resets the candidate and marks the estimate
degraded; it never increments `observed`. Coverage is episode-scoped (reset when a
new stationarity episode begins).

## 5. Queue evidence

Neighbour set `N` within `queue_radius`, with longitudinal alignment `a_j ∈ {0,1}`:

```
a_j = 1  if |cos θ_j| ≥ cos 45°   (flow axis, ahead or behind)
headway_j = |(p_j − g) · f̂|      if aligned, else ||p_j − g||
```

```
stationary_neighbours = |{ j ∈ N : stationary_j ∧ a_j }|
queue_likely = stationary_neighbours ≥ queue_min_neighbors
               ∧ min_j headway_j ≤ queue_headway
```

If `N = ∅`, context is `CONTEXT_UNKNOWN` (never "isolated"). `ISOLATED_STOP` requires
observed moving neighbours and no stationary neighbour.

## 6. Mandatory gates

An event is emitted only if **all** hold:

```
zone valid ∧ resolution match ∧ observations ≥ min_observations
∧ stationary ∧ observed_duration ≥ min_stationary_duration_s
∧ coverage ≥ min_observed_coverage
∧ observation_quality ≥ min_observation_quality
∧ geometry_quality ≥ min_geometry_quality
∧ metric claims valid
```

## 7. Explainability score

With features normalised to `[0, 1]`:

```
Z = 1 if |s(g)| ≥ 4 px else 0.7                     (zone/geometry reliability)
M = 1 − min(1, v / (2·v_e))                         (motion consistency)
D = min(1, observed / min_stationary_duration_s)    (duration ratio)
Q = observation_quality
C = 1 if QUEUE_LIKELY else 0
U = 1 − coverage

S = w_z·Z + w_s·M + w_t·D + w_q·Q − w_c·C − w_u·U,   S ∈ [0, 1]
```

Default weights `(0.30, 0.30, 0.20, 0.10, 0.25, 0.15)`. The score does not decide;
gates do. `M` uses `v_e` from the unit-appropriate threshold set.

## 8. Quality indicators

```
observation = 0.55·clamp(conf/0.6) + 0.30·clamp(box_h/60) + 0.15·clamp(1 − gap/max_gap)
geometry    = 0.45 (uncalibrated) | 0.5 + 0.5·clamp(reliability) (calibrated)
coverage    = clamp(observed/elapsed)
context     = 1 if context known else 0.4
overall     = 0.35·geometry + 0.35·observation + 0.20·coverage + 0.10·context
```

Multiplicative penalties: box below `min_box_height_px` ×0.5; non-normal frame quality
×0.8; near-boundary ×0.8 on geometry. All values remain heuristics.

## 9. Event identity

```
event_id = "evt_" + sha256(source_id | session_id | track_id | zone_id | start_s)[:20]
```

so replaying the same observations yields the same ids and separate episodes never
collide.

## 10. Explicitly not implemented

Learned event classification, probabilistic uncertainty (covariance propagation,
Bayesian posteriors), multi-camera association, optical-flow compensation, and
metric depth. Any claim about those would be future work.
