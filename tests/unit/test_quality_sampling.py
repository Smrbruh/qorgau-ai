"""Quality assessment uses the same luma grid as full-image conversion."""

import cv2
import numpy as np

from qorgau.vision.quality import assess_frame_quality


def test_color_sampling_matches_full_image_luma():
    color = np.random.default_rng(33).integers(0, 256, (540, 960, 3), dtype=np.uint8)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    assert assess_frame_quality(color) == assess_frame_quality(gray)
