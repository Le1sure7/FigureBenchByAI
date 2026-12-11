import cv2
import numpy as np

from photo_workbench.analysis import assess, overlay


def _sample():
    rgb = np.full((160, 180, 3), (190, 196, 198), np.uint8)
    cv2.ellipse(rgb, (92, 104), (48, 42), 0, 0, 360, (180, 32, 24), -1)
    cv2.circle(rgb, (92, 57), 23, (212, 100, 88), -1)
    return rgb


def test_guided_segmentation_and_original_unchanged():
    source = _sample()
    stored = source.copy()
    result = assess(source, (.18, .13, .85, .96))
    assert result.mask[96, 90] == 255 and result.mask[6, 6] == 0
    assert .15 < result.metrics["area"] < .6
    assert result.recommendation in {"A", "B", "C"}
    assert "反光" in result.findings
    assert overlay(source, result.mask).shape == source.shape
    assert np.array_equal(source, stored)


def test_uniform_scene_is_rejected():
    result = assess(np.full((100, 100, 3), 128, np.uint8))
    assert result.recommendation == "C" and result.confidence <= .20
