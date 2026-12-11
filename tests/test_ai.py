import json
import os
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

from photo_workbench.ai_retouch import DIGEST, propose
from photo_workbench.depth import Geometry, Masks
from photo_workbench.editor import EditorDialog
from photo_workbench.handoff import build_handoff
from photo_workbench.imaging import load_photo
from photo_workbench.postprocess import Recipe, effects
from photo_workbench.project import export_photo, restore_recipe


def fixture_photo():
    rgb = np.full((400, 300, 3), 230, np.uint8)
    cv2.ellipse(rgb, (150, 210), (78, 142), 0, 0, 360, (72, 26, 33), -1)
    cv2.circle(rgb, (145, 116), 59, (115, 50, 53), -1)
    return rgb


def test_real_cpu_network():
    plan = propose(fixture_photo(), (400, 300))
    assert plan.mask.shape == (400, 300)
    assert plan.mask[200, 150] > 190 and plan.mask[10, 10] < 50
    assert 0 < plan.lift <= 90
    with pytest.raises(ValueError, match="层次不足"):
        propose(np.zeros((96, 96, 3), np.uint8), (96, 96))


def test_ai_bounds_and_disable():
    rgb = fixture_photo()
    masks = Masks(np.zeros(rgb.shape[:2], np.uint8)).layers
    masks["ai"] = np.full(rgb.shape[:2], 255, np.uint8)
    masks["protect"][160:195, 100:160] = 255
    cfg = Recipe(ai_on=True, ai_lift=90, ai_lights=40, ai_texture=35, ai_noise=25)
    geometry = Geometry(None, "mask", "")
    result, layers = effects(rgb, masks, geometry, cfg, include_layers=True)
    assert layers[-1].name == "AI Retouch"
    diff = cv2.absdiff(rgb, result)
    assert diff.max() <= 15 and diff[220, 150].max() > 0
    assert not diff[masks["protect"] == 255].any()
    for off in (replace(cfg, ai_on=False), replace(cfg, ai_amount=0)):
        assert np.array_equal(effects(rgb, masks, geometry, off)[0], rgb)


def test_ai_project_and_handoff(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    path = source / "sample.png"
    Image.fromarray(fixture_photo()).save(path)
    photo = load_photo(path)
    masks = Masks(np.full((400, 300), 255, np.uint8)).layers
    masks["ai"] = masks["subject"].copy()
    cfg = Recipe(ai_on=True, ai_lift=65)
    output, record = export_photo(photo, tmp_path / "out", cfg, masks, "PNG", 98, None)
    assert json.loads(record.read_bytes())["model"]["sha256"] == DIGEST
    restored, restored_masks = restore_recipe(record, photo)
    assert restored == cfg and np.array_equal(restored_masks.layers["ai"], masks["ai"])
    ps = build_handoff(photo, tmp_path / "ps", cfg, masks)
    assert (ps / "layer-ai-mask.png").is_file()
    assert (ps / "reference.png").read_bytes() == output.read_bytes()


def test_adjustments_scroll_and_editable_values(tmp_path):
    app = QApplication.instance() or QApplication([])
    path = tmp_path / "sample.png"
    Image.fromarray(fixture_photo()).save(path)
    editor = EditorDialog(load_photo(path), tmp_path, None, auto=False)
    try:
        editor.resize(760, 490)
        editor.controls.setCurrentIndex(2)
        editor.show()
        app.processEvents()
        area = editor.controls.currentWidget()
        assert area.verticalScrollBar().maximum() > 0
        assert area.horizontalScrollBar().maximum() == 0
        assert area.widget().width() <= area.viewport().width()
        assert area.widget().grab().toImage().pixelColor(2, 2).lightness() < 100
        editor._use_plan(propose(fixture_photo(), (400, 300)))
        assert editor.recipe().ai_on and not editor.recipe().depth_on
        editor.ai_on.click()
        assert not editor.recipe().ai_on
        editor.ai_on.click()
        assert editor.recipe().ai_on
    finally:
        editor.close()
