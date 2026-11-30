# Test fixtures

## `street_traffic_cc0.jpg`

- Purpose: real-inference smoke test (`tests/integration/test_real_inference.py`).
- Source: Wikimedia Commons, "Expressway traffic and roadside vegetation to the
  left of the OAU campus gate".
  https://commons.wikimedia.org/wiki/File:Expressway_traffic_and_roadside_vegetation_to_the_left_of_the_OAU_campus_gateStreet_view_of_vehicles_traveling_along_the_expressway_section_stretching_to_the_left_of_the_OAU_campus_entrance.jpg
- Author: Wikimedia user Eminence190 ("Own work").
- License: CC0 1.0 Universal (public domain dedication) - no attribution required,
  credited here as a courtesy. Redistribution is permitted.
- Retrieved: 2026-11-30, 960 px wide thumbnail.
- SHA-256: `c20cc2f3d14a7febc6df5f1081c5c0a7653f47364605a9fb0a6a6f4a82a1bd15`
- Contents: a daytime urban expressway with a light truck, cars, a minibus, a
  motorcycle and pedestrians. Used only to prove that the detector produces real
  vehicle boxes; it is not a benchmark and carries no ground-truth annotations.

This is a published CC0 photograph, not surveillance footage. No other media
fixtures are committed: the validation clip is downloaded separately and is
git-ignored (see `data/README.md`).
