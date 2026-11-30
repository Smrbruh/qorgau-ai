"""Independent synthetic fixtures and physical-identity matching checks."""

import numpy as np
from benchmarks.scientific_p52 import score_scene, stratified_draws

from qorgau.intelligence.evaluation.baselines import Prediction
from qorgau.intelligence.evaluation.stress_scenarios import build_stress_scene


def test_scene_is_reproducible_and_fragments_keep_latent_identity():
    scene = build_stress_scene("fragmentation", 520_007)
    assert scene == build_stress_scene("fragmentation", 520_007)
    ids = {track.track_id for frame in scene.frames for track in frame.tracks}
    assert {1, 101} <= ids
    assert scene.identities[1] == scene.identities[101]
    timestamps = [frame.timestamp_s for frame in scene.frames]
    assert np.all(np.diff(timestamps) > 0)
    assert len(set(np.round(np.diff(timestamps), 4))) > 5


def test_matching_counts_late_fragment_as_duplicate_and_unrelated_track_as_false_positive():
    scene = build_stress_scene("fragmentation", 520_007)
    (truth,) = scene.truth
    predictions = [
        Prediction(101, scene.zone.zone_id, truth.onset_s + 4.0, None, "B4"),
        Prediction(1, scene.zone.zone_id, truth.onset_s + 0.5, None, "B4"),
        Prediction(2, scene.zone.zone_id, truth.onset_s, None, "B4"),
    ]
    np.testing.assert_allclose(score_scene(scene, predictions), [1, 2, 0, 1, 0.5])


def test_bootstrap_preserves_case_sizes():
    draws = stratified_draws(4, 30, strata=3)
    assert draws.shape == (30, 12)
    assert set(draws[:, :4].flat) == set(range(4))
    assert set(draws[:, 4:8].flat) == set(range(4, 8))
