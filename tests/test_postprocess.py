import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from photo_workbench.depth import Geometry, Masks
from photo_workbench.handoff import build_handoff
from photo_workbench.imaging import load_photo
from photo_workbench.postprocess import Color, Recipe, effects
from photo_workbench.project import export_photo, restore_recipe


def test_local_operations_protect_and_disable():
    pixels = np.full((120, 140, 3), (80, 90, 106), dtype=np.uint8)
    pixels[45:75, 50:75] = [140, 35, 25]
    masks = Masks(np.zeros(pixels.shape[:2], np.uint8)).layers
    masks["protect"][10:25, 10:25] = 255
    geom = Geometry(None, "mask", "")
    off, _ = effects(pixels, masks, geom, Recipe(color=Color(exposure=.30)))
    on, _ = effects(pixels, masks, geom, Recipe(color_on=True, color=Color(exposure=.30)))
    assert np.array_equal(off, pixels)
    assert np.array_equal(on[12, 12], pixels[12, 12])
    assert on[0, 0, 0] > pixels[0, 0, 0]

    pixels[75, 85] = 5
    masks["retouch"][73:78, 83:88] = 255
    out, _ = effects(pixels, masks, geom, Recipe(repair_on=True))
    assert out[75, 85, 0] > 50
    assert np.array_equal(out[0, 0], pixels[0, 0])


def test_safe_exports_with_editable_recipe_and_ps_package(tmp_path):
    origin_dir = tmp_path / "原片"
    origin_dir.mkdir()
    file = origin_dir / "手办.png"
    Image.new("RGBA", (170, 100), (20, 60, 90, 196)).save(file)
    before = file.read_bytes()
    photo = load_photo(file)
    settings = Recipe(color_on=True, color=Color(exposure=.25))
    masks = Masks(np.zeros((100, 170), np.uint8)).layers
    target = tmp_path / "成品"
    for fmt in ("PNG", "JPEG", "TIFF"):
        exported, recipe_path = export_photo(photo, target, settings, masks, fmt, 98, None)
        with Image.open(exported) as image:
            assert image.size == (170, 100) and image.info["icc_profile"]
            if fmt != "JPEG":
                assert image.getpixel((0, 0))[3] == 196
        recipe, restored = restore_recipe(recipe_path, photo)
        assert recipe == settings and np.array_equal(restored.layers["protect"], masks["protect"])
    assert len(list(target.iterdir())) == 3
    with pytest.raises(ValueError, match="输入"):
        export_photo(photo, origin_dir, settings, masks, "PNG", 100, 60)
    handoff = build_handoff(photo, tmp_path / "handoff", settings, masks)
    spec = json.loads((handoff / "photoshop.json").read_text(encoding="utf-8"))
    assert (spec["width"], spec["height"]) == (170, 100)
    assert (handoff / spec["adjustment_mask"]).stat().st_size == 170 * 100
    for layer in spec["layers"]:
        assert (handoff / layer["mask"]).stat().st_size == 170 * 100
        with Image.open(handoff / layer["raster"]) as raster:
            assert raster.size == (170, 100)
    assert (handoff / "导入手办后期.psjs").is_file()
    jsx = (handoff / "Build-PSD.jsx").read_text(encoding="utf-8")
    assert "__PACKAGE__" not in jsx and json.dumps(spec, ensure_ascii=True) in jsx
    with Image.open(handoff / "adjustment-mask.png") as adjustment:
        assert adjustment.mode == "L"
        assert adjustment.tobytes() == (handoff / spec["adjustment_mask"]).read_bytes()
    assert file.read_bytes() == before

def test_background_denoise_keeps_subject_pixels():
    rng = np.random.default_rng(15)
    rgb = rng.integers(95, 114, (90, 112, 3), dtype=np.uint8)
    fg = np.zeros(rgb.shape[:2], np.uint8)
    fg[30:55, 35:75] = 255
    masks = Masks(fg).layers
    tuned, _ = effects(rgb, masks, Geometry(None, "mask", ""), Recipe(background_denoise=.85))
    assert np.array_equal(tuned[fg > 0], rgb[fg > 0])
    assert np.any(tuned[fg == 0] != rgb[fg == 0])
